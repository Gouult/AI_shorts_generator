from __future__ import annotations

import asyncio
import html
import json
import math
import os
import re
import time
import unicodedata
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any
from urllib.parse import quote

from cache_utils import file_stamp, read_json, stamp_matches, write_json


NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_NVIDIA_MODEL = "poolside/laguna-xs-2.1"
RESEARCH_VERSION = 3
SCRIPT_PROMPT_VERSION = 14
MIN_NARRATION_WORDS = 100
MAX_NARRATION_WORDS = 130
TARGET_NARRATION_WORDS = 110
TARGET_NARRATION_LOW = 104
TARGET_NARRATION_HIGH = 116
NVIDIA_MODEL_FALLBACKS = ("poolside/laguna-xs-2.1",)
DEFAULT_MODEL_TIMEOUT = 120.0
NVIDIA_MODEL_TIMEOUTS = {
    "stepfun-ai/step-5-preview": 20.0,
    # qwen4-35b-a3b on the NVIDIA gateway can take 2-3 minutes per request when
    # it is busy; a short timeout makes every topic fall back before it answers.
    "qwen/qwen4-35b-a3b": 300.0,
    "poolside/laguna-xs-2.1": 120.0,
}
JSON_OBJECT_MODELS = {"poolside/laguna-xs-2.1"}
QWEN_MODEL_PREFIXES = ("qwen/",)
WIKIPEDIA_API_URL = "https://en.wikipedia.org/w/api.php"
MAX_SOURCE_CHARACTERS = 8000
MAX_RESEARCH_CHARACTERS = 45000
MAX_RESEARCH_SOURCES = 6
WIKIPEDIA_ATTEMPTS = 5
WIKIPEDIA_PAUSE_SECONDS = 0.35


@dataclass(frozen=True)
class Source:
    title: str
    url: str
    text: str


@dataclass(frozen=True)
class Research:
    topic: str
    sources: list[Source]


@dataclass(frozen=True)
class Hook:
    text: str
    score: float


@dataclass(frozen=True)
class Scene:
    narration: str
    keywords: list[str]

    @property
    def keyword(self) -> str:
        return self.keywords[0]


@dataclass(frozen=True)
class GeneratedScript:
    title: str
    alternative_titles: list[str]
    description: str
    hashtags: list[str]
    hooks: list[Hook]
    scenes: list[Scene]


def research_to_dict(research: Research) -> dict[str, Any]:
    return asdict(research)


def script_to_dict(script: GeneratedScript) -> dict[str, Any]:
    return asdict(script)


_RESEARCH_RULES: tuple[dict[str, Any], ...] = (
    {
        "signals": (
            {"atom", "atoms", "element", "elements", "molecule", "molecules", "matter"},
            {"star", "stars", "stellar", "supernova", "supernovae", "sun", "universe", "cosmos", "cosmic"},
        ),
        "titles": (
            "Stellar nucleosynthesis",
            "Abundance of the chemical elements",
            "Supernova nucleosynthesis",
            "Big Bang nucleosynthesis",
            "Nucleosynthesis",
        ),
        "context": (
            "nucleosynthesis", "star", "stellar", "supernova", "big bang", "hydrogen",
            "helium", "carbon", "oxygen", "iron", "universe", "neutron star", "heavy elements",
        ),
    },
    {
        "signals": (
            {"atom", "atoms", "element", "elements", "molecule", "molecules", "cell", "cells", "water"},
            {"body", "human", "humans", "you", "your", "people"},
        ),
        "titles": ("Composition of the human body", "Human body"),
        "context": (
            "human body", "oxygen", "carbon", "hydrogen", "nitrogen", "calcium",
            "phosphorus", "water", "atoms", "mass", "elements",
        ),
    },
    {
        "signals": (
            {"star", "stars", "stellar", "sun", "supernova", "supernovae"},
            {"explode", "explodes", "exploding", "explosion", "explosions", "blast", "burst"},
        ),
        "titles": (
            "Supernova", "Type II supernova", "Stellar evolution",
            "Supernova nucleosynthesis", "Betelgeuse", "Crab Nebula",
        ),
        "context": (
            "supernova", "massive star", "explosion", "iron core", "collapse",
            "neutrino", "shock wave", "red supergiant", "nebula", "gravity",
        ),
    },
    {
        "signals": (
            {"sun"},
            {"disappear", "disappeared", "disappears", "disappearance", "vanish", "vanishes", "gone"},
        ),
        "titles": (
            "Sun", "Earth's orbit", "Future of Earth", "Solar System",
            "Earth", "Photosynthesis",
        ),
        "context": (
            "sun", "earth", "gravity", "orbit", "light", "minutes", "seconds",
            "temperature", "photosynthesis", "solar system", "energy",
        ),
    },
    {
        "signals": ({"quasar", "quasars"},),
        "titles": (
            "Quasar", "Active galactic nucleus", "Supermassive black hole",
            "Accretion disk", "Blazar", "TON 618",
        ),
        "context": (
            "quasar", "active galactic nucleus", "black hole", "accretion",
            "luminosity", "jet", "redshift", "galaxy", "brightest",
        ),
    },
    {
        "signals": (
            {"galaxy", "galaxies"},
            {"collide", "collides", "colliding", "collision", "merge", "merges", "merger", "merging"},
        ),
        "titles": (
            "Galaxy merger", "Interacting galaxy", "Galaxy formation and evolution",
            "Antennae Galaxies", "Mice Galaxies", "Andromeda Galaxy",
        ),
        "context": (
            "galaxy", "merger", "collision", "tidal", "stars", "Andromeda",
            "Milky Way", "black hole", "billion", "starburst",
        ),
    },
    {
        "signals": (
            {"coldest"},
            {"universe", "space", "place", "spot", "location"},
        ),
        "titles": (
            "Boomerang Nebula", "Absolute zero", "Cosmic microwave background",
            "Nebula", "Outer space", "Kelvin",
        ),
        "context": (
            "coldest", "temperature", "kelvin", "Boomerang Nebula", "absolute zero",
            "universe", "space", "degrees", "minus",
        ),
    },
    {
        "signals": ({"neutron"}, {"star", "stars"}),
        "titles": (
            "Neutron star", "Pulsar", "Magnetar", "Nuclear pasta",
            "Supernova", "Gravitational collapse",
        ),
        "context": (
            "neutron star", "core", "crust", "density", "teaspoon", "mass",
            "pulsar", "magnetic field", "neutronium", "gravity",
        ),
    },
    {
        "signals": (
            {"moon"},
            {"drift", "drifts", "drifting", "away", "recede", "recedes", "receding", "far"},
        ),
        "titles": (
            "Lunar distance", "Tidal acceleration", "Moon",
            "Orbit of the Moon", "Earth's rotation", "Tide",
        ),
        "context": (
            "moon", "Earth", "tides", "angular momentum", "centimeters",
            "year", "recede", "orbit", "day", "rotation",
        ),
    },
    {
        "signals": (
            {"space"},
            {"silent", "sound", "sounds", "noise", "hear", "heard"},
        ),
        "titles": (
            "Sound", "Outer space", "Vacuum", "Interstellar medium",
            "Acoustics", "Longitudinal wave",
        ),
        "context": (
            "sound", "vacuum", "medium", "wave", "pressure", "space", "air",
            "particles", "vibrate", "hear",
        ),
    },
    {
        "signals": (
            {"human", "body", "humans", "astronaut", "astronauts"},
            {"space", "spaceflight", "microgravity", "weightlessness"},
        ),
        "titles": (
            "Effect of spaceflight on the human body", "Weightlessness",
            "Space adaptation syndrome", "Astronaut", "Microgravity",
            "Health threat from cosmic rays",
        ),
        "context": (
            "astronaut", "spaceflight", "microgravity", "muscle", "bone", "fluid",
            "heart", "radiation", "body", "space",
        ),
    },
    {
        "signals": ({"fate", "end"}, {"universe", "cosmos"}),
        "titles": (
            "Ultimate fate of the universe", "Future of an expanding universe",
            "Heat death of the universe", "Big Crunch", "Big Rip", "Dark energy",
        ),
        "context": (
            "universe", "expansion", "dark energy", "heat death", "big freeze",
            "big rip", "big crunch", "entropy", "trillion", "future",
        ),
    },
    {
        "signals": ({"mars"},),
        "titles": (
            "Mars", "Human mission to Mars", "Colonization of Mars",
            "Terraforming of Mars", "Water on Mars", "Atmosphere of Mars",
        ),
        "context": (
            "Mars", "human", "mission", "colony", "water", "atmosphere",
            "radiation", "gravity", "temperature", "oxygen",
        ),
    },
    {
        "signals": ({"age"}, {"universe"}),
        "titles": (
            "Age of the universe", "Cosmic microwave background", "Hubble's law",
            "Lambda-CDM model", "Expansion of the universe", "Big Bang",
        ),
        "context": (
            "age", "universe", "billion", "years", "expansion", "Hubble",
            "cosmic microwave background", "Big Bang", "galaxy",
        ),
    },
    {
        "signals": ({"vu", "deja"},),
        "titles": (
            "Déjà vu", "Jamais vu", "Presque vu", "Déjà vécu",
            "Temporal lobe epilepsy", "Cortical spreading depression",
        ),
        "context": (
            "déjà vu", "familiar", "memory", "recognition", "temporal lobe",
            "brain", "illusion", "past", "experience",
        ),
    },
    {
        "signals": ({"nino", "nina", "enso"},),
        "titles": (
            "El Niño", "El Niño–Southern Oscillation", "La Niña",
            "Walker circulation", "Pacific Ocean", "Trade wind",
        ),
        "context": (
            "El Niño", "Pacific", "ocean", "temperature", "trade winds",
            "upwelling", "weather", "La Niña", "equator",
        ),
    },
    {
        "signals": ({"gulf"}, {"stream"}),
        "titles": (
            "Gulf Stream", "Atlantic meridional overturning circulation",
            "Thermohaline circulation", "Ocean current", "Climate",
            "North Atlantic Current",
        ),
        "context": (
            "Gulf Stream", "Atlantic", "current", "warm", "heat", "Europe",
            "climate", "circulation", "ocean", "salinity",
        ),
    },
    {
        "signals": ({"information"}, {"paradox"}),
        "titles": (
            "Black hole information paradox", "Firewall (physics)",
            "Holographic principle", "Hawking radiation", "Black hole",
            "Quantum mechanics",
        ),
        "context": (
            "information", "paradox", "black hole", "quantum", "Hawking radiation",
            "horizon", "unitarity", "entropy", "holographic",
        ),
    },
    {
        "signals": ({"gps"},),
        "titles": (
            "Global Positioning System", "Time dilation", "Gravitational time dilation",
            "Theory of relativity", "Satellite navigation", "Atomic clock",
        ),
        "context": (
            "GPS", "satellite", "clock", "time dilation", "relativity", "gravity",
            "nanoseconds", "position", "orbit", "speed",
        ),
    },
    {
        "signals": ({"artemis", "nasa", "orion"},),
        "titles": (
            "Artemis program", "Artemis II", "Lunar Gateway",
            "Orion (spacecraft)", "Space Launch System", "NASA",
        ),
        "context": (
            "Artemis", "NASA", "Moon", "Orion", "Space Launch System",
            "astronaut", "lunar", "mission", "Gateway",
        ),
    },
    {
        "signals": ({"europa"},),
        "titles": (
            "Europa (moon)", "Europa Clipper", "Ocean world",
            "Planetary habitability", "Tidal heating", "Ice sheet",
        ),
        "context": (
            "Europa", "Jupiter", "ice", "subsurface ocean", "water", "life",
            "clipper", "probe", "habitable", "crust",
        ),
    },
    {
        "signals": ({"3i", "atlas"},),
        "titles": (
            "3I/ATLAS", "Interstellar object", "ʻOumuamua",
            "2I/Borisov", "Comet", "Oort cloud",
        ),
        "context": (
            "interstellar", "comet", "object", "3I/ATLAS", "trajectory",
            "solar system", "Oumuamua", "Borisov", "hyperbolic",
        ),
    },
    {
        "signals": ({"webb", "dots"},),
        "titles": (
            "Little red dots", "James Webb Space Telescope", "Supermassive black hole",
            "Active galactic nucleus", "Galaxy formation and evolution", "Redshift",
        ),
        "context": (
            "little red dots", "James Webb", "galaxy", "black hole", "redshift",
            "early universe", "infrared", "accretion",
        ),
    },
    {
        "signals": ({"void"},),
        "titles": (
            "Boötes Void", "Void (astronomy)", "Large-scale structure of the universe",
            "Galaxy filament", "Observable universe", "Supercluster",
        ),
        "context": (
            "void", "Boötes", "galaxy", "empty", "large-scale structure",
            "filament", "universe", "diameter", "light-years",
        ),
    },
    {
        "signals": ({"neptune"}, {"diamond", "diamonds", "rain", "rains"}),
        "titles": (
            "Diamond rain", "Neptune", "Ice giant", "Uranus",
            "Superionic water", "Mantle (geology)",
        ),
        "context": (
            "Neptune", "diamond", "diamonds", "rain", "pressure", "hydrogen",
            "helium", "ice giant", "interior", "methane",
        ),
    },
    {
        "signals": ({"blind"}, {"spot", "eye"}),
        "titles": (
            "Blind spot (vision)", "Optic disc", "Retina", "Visual system",
            "Human eye", "Photoreceptor cell",
        ),
        "context": (
            "blind spot", "optic disc", "retina", "optic nerve", "eye",
            "photoreceptor", "brain", "vision", "fill in",
        ),
    },
    {
        "signals": ({"stomach"},),
        "titles": (
            "Stomach", "Gastric acid", "Mucus", "Digestion",
            "Peptic ulcer disease", "Epithelium",
        ),
        "context": (
            "stomach", "acid", "mucus", "lining", "digest", "protease",
            "pepsin", "cells", "ulcer", "barrier",
        ),
    },
    {
        "signals": ({"bones", "bone"}, {"broken", "break", "breaks", "repair", "heal", "heals"}),
        "titles": (
            "Bone healing", "Bone fracture", "Bone", "Callus",
            "Osteoblast", "Wolff's law",
        ),
        "context": (
            "bone", "fracture", "healing", "callus", "osteoblast", "calcium",
            "collagen", "cast", "remodeling", "weeks",
        ),
    },
    {
        "signals": ({"jellyfish"},),
        "titles": (
            "Turritopsis dohrnii", "Biological immortality", "Jellyfish",
            "Transdifferentiation", "Medusa (biology)", "Polyp (zoology)",
        ),
        "context": (
            "jellyfish", "immortal", "Turritopsis", "life cycle", "polyp",
            "medusa", "cells", "reverse", "age", "death",
        ),
    },
    {
        "signals": ({"octopus", "octopuses"},),
        "titles": (
            "Octopus", "Cephalopod", "Chromatophore", "Circulatory system",
            "Hemocyanin", "Heart",
        ),
        "context": (
            "octopus", "heart", "hearts", "blood", "hemocyanin", "gills",
            "oxygen", "circulatory", "blue", "arms", "skin", "chromatophore",
            "pigment", "cells", "camouflage", "color",
        ),
    },
    {
        "signals": ({"tardigrade", "tardigrades"},),
        "titles": (
            "Tardigrade", "Cryptobiosis", "Anhydrobiosis", "Extremophile",
            "Desiccation", "Space exposure",
        ),
        "context": (
            "tardigrade", "water bear", "cryptobiosis", "tun", "survive",
            "vacuum", "radiation", "space", "freeze", "dry",
        ),
    },
    {
        "signals": ({"sharks"}, {"trees", "older"}),
        "titles": (
            "Shark", "Evolution of sharks", "Tree", "Evolutionary history of plants",
            "Devonian", "Agnatha",
        ),
        "context": (
            "shark", "sharks", "evolution", "million years", "tree", "trees",
            "Devonian", "jaw", "cartilage", "older",
        ),
    },
    {
        "signals": ({"fungus", "fungi"}, {"ant", "ants"}),
        "titles": (
            "Ophiocordyceps unilateralis", "Cordyceps", "Carpenter ant",
            "Entomopathogenic fungus", "Infection", "Behavior-altering parasite",
        ),
        "context": (
            "fungus", "ant", "Cordyceps", "Ophiocordyceps", "infect", "spores",
            "brain", "behavior", "bite", "leaf", "death grip",
        ),
    },
    {
        "signals": ({"largest", "biggest"}, {"organism", "living"}),
        "titles": (
            "Largest organisms", "Pando (tree)", "Armillaria ostoyae",
            "Blue whale", "Honey fungus", "Giant sequoia",
        ),
        "context": (
            "largest", "organism", "Pando", "aspen", "Armillaria", "fungus",
            "blue whale", "clone", "weight", "acres",
        ),
    },
    {
        "signals": ({"summer"}, {"without", "year"}),
        "titles": (
            "Year Without a Summer", "Mount Tambora", "1815 eruption of Mount Tambora",
            "Volcanic winter", "1816", "Climate anomaly",
        ),
        "context": (
            "1816", "Year Without a Summer", "Tambora", "volcano", "eruption",
            "ash", "climate", "temperature", "frost", "famine",
        ),
    },
    {
        "signals": ({"dancing"}, {"plague"}),
        "titles": (
            "Dancing plague of 1518", "Dancing mania", "Ergotism",
            "Mass psychogenic illness", "Strasbourg", "Tarantism",
        ),
        "context": (
            "1518", "Strasbourg", "dancing", "plague", "mania", "people",
            "days", "died", "ergot", "stress", "mass hysteria",
        ),
    },
    {
        "signals": ({"molasses"},),
        "titles": (
            "Great Molasses Flood", "Molasses", "Boston",
            "North End, Boston", "1919", "Storage tank",
        ),
        "context": (
            "molasses", "flood", "Boston", "1919", "tank", "wave",
            "distillery", "killed", "injured", "North End",
        ),
    },
    {
        "signals": ({"eratosthenes"},),
        "titles": (
            "Eratosthenes", "Earth's circumference", "History of geodesy",
            "Alexandria", "Syene", "Ancient Greek astronomy",
        ),
        "context": (
            "Eratosthenes", "Earth", "circumference", "Alexandria", "Syene",
            "shadow", "well", "camel", "degrees", "stadia", "sun",
        ),
    },
    {
        "signals": ({"chernobyl"},),
        "titles": (
            "Chernobyl disaster", "Chernobyl Exclusion Zone", "RBMK",
            "Effects of the Chernobyl disaster", "Chernobyl",
            "Nuclear and radiation accidents and incidents",
        ),
        "context": (
            "Chernobyl", "reactor", "1986", "explosion", "graphite", "RBMK",
            "radiation", "Pripyat", "fire", "steam",
        ),
    },
    {
        "signals": ({"carrington"},),
        "titles": (
            "Carrington Event", "Solar storm", "Geomagnetic storm",
            "Solar flare", "Aurora", "Space weather",
        ),
        "context": (
            "Carrington", "1859", "solar storm", "flare", "coronal mass ejection",
            "telegraph", "aurora", "geomagnetic", "power grid",
        ),
    },
    {
        "signals": ({"antikythera"},),
        "titles": (
            "Antikythera mechanism", "Antikythera wreck", "Ancient Greek astronomy",
            "Gear", "Saros (astronomy)", "Differential (mechanical device)",
        ),
        "context": (
            "Antikythera", "mechanism", "gears", "bronze", "shipwreck",
            "astronomy", "eclipse", "calendar", "Greeks", "clockwork",
        ),
    },
    {
        "signals": ({"supervolcano", "yellowstone"},),
        "titles": (
            "Supervolcano", "Yellowstone Caldera", "Caldera",
            "Volcanic explosivity index", "Toba catastrophe theory",
            "Mount Tambora",
        ),
        "context": (
            "supervolcano", "Yellowstone", "caldera", "eruption", "magma",
            "ash", "VEI", "Toba", "climate", "chamber",
        ),
    },
    {
        "signals": ({"twinkle", "twinkles", "twinkling"},),
        "titles": (
            "Twinkling", "Astronomical seeing", "Atmospheric refraction",
            "Star", "Sirius", "Planet",
        ),
        "context": (
            "twinkle", "twinkling", "scintillation", "atmosphere", "air",
            "turbulence", "refraction", "point source", "star", "planet",
        ),
    },
    {
        "signals": ({"sky"}, {"blue"}),
        "titles": (
            "Diffuse sky radiation", "Rayleigh scattering", "Sky", "Blue",
            "Sunset", "Atmospheric optics",
        ),
        "context": (
            "sky", "blue", "Rayleigh scattering", "sunlight", "atmosphere",
            "wavelength", "molecules", "light", "sunset", "color",
        ),
    },
    {
        "signals": ({"volcano", "volcanoes", "volcanic"},),
        "titles": (
            "Volcano", "Types of volcanic eruptions", "Magma", "Lava",
            "Volcanic gas", "Subduction",
        ),
        "context": (
            "volcano", "eruption", "magma", "pressure", "gas", "lava", "ash",
            "vent", "chamber", "crust", "plate",
        ),
    },
    {
        "signals": ({"goosebumps"},),
        "titles": (
            "Goose bumps", "Vestigiality", "Arrector pili muscle", "Hair",
            "Thermoregulation", "Fight-or-flight response",
        ),
        "context": (
            "goosebumps", "goose bumps", "hair", "follicle", "muscle", "cold",
            "fear", "adrenaline", "ancestors", "fur", "skin",
        ),
    },
    {
        "signals": ({"age", "ages", "aging", "ageing"},),
        "exclude": {"universe", "ice", "stone", "bronze", "iron", "gilded"},
        "titles": (
            "Ageing", "Senescence", "Evolution of ageing",
            "Free-radical theory of aging", "Telomere", "Cellular senescence",
        ),
        "context": (
            "ageing", "aging", "cells", "damage", "telomeres", "lifespan",
            "repair", "evolution", "death", "old",
        ),
    },
    {
        "signals": ({"dream", "dreams", "dreaming"},),
        "titles": (
            "Dream", "Oneirology", "Rapid eye movement sleep", "Sleep",
            "Activation-synthesis hypothesis", "Lucid dream",
        ),
        "context": (
            "dream", "dreams", "REM", "sleep", "brain", "memory", "emotion",
            "neurons", "activation", "theory",
        ),
    },
    {
        "signals": (
            {"life"},
            {"begin", "begins", "began", "origin", "origins", "start", "started"},
        ),
        "titles": (
            "Abiogenesis", "Earliest known life forms", "RNA world",
            "Miller–Urey experiment", "Last universal common ancestor", "Protocell",
        ),
        "context": (
            "origin", "life", "molecules", "RNA", "amino acids", "early Earth",
            "ocean", "replication", "protocell", "chemistry",
        ),
    },
    {
        "signals": ({"fermi"},),
        "titles": (
            "Fermi paradox", "Drake equation", "Great Filter",
            "Search for extraterrestrial intelligence", "Hart–Tipler argument",
            "Wow! signal",
        ),
        "context": (
            "Fermi paradox", "aliens", "civilizations", "galaxy", "radio",
            "Drake equation", "Great Filter", "interstellar", "extraterrestrial",
        ),
    },
    {
        "signals": ({"wormhole", "wormholes"},),
        "titles": (
            "Wormhole", "Ellis wormhole", "Traversable wormhole",
            "Non-orientable wormhole", "Kip Thorne", "General relativity",
        ),
        "context": (
            "wormhole", "spacetime", "Einstein", "Rosen bridge", "throat",
            "traversable", "exotic matter", "quantum", "gravity",
        ),
    },
    {
        "signals": ({"stars", "star"}, {"parts", "space"}),
        "titles": (
            "Olbers' paradox", "Extinction (astronomy)", "Dark nebula",
            "Interstellar medium", "Cosmic dust", "Night sky",
        ),
        "context": (
            "stars", "dark", "night sky", "dust", "extinction", "visible",
            "light", "Olbers", "universe", "blocked", "Milky Way",
        ),
    },
    {
        "signals": ({"drake"},),
        "titles": (
            "Drake equation", "Frank Drake", "Fermi paradox",
            "Search for extraterrestrial intelligence", "Extraterrestrial life",
            "Great Filter",
        ),
        "context": (
            "Drake equation", "Frank Drake", "civilizations", "planets", "life",
            "radio", "galaxy", "probability", "communication", "stars",
        ),
    },
    {
        "signals": ({"kardashev"},),
        "titles": (
            "Kardashev scale", "Nikolai Kardashev", "Planetary civilization",
            "Dyson sphere", "Stellar engine", "Megastructure",
        ),
        "context": (
            "Kardashev", "civilization", "energy", "Type I", "Type II",
            "Type III", "galaxy", "Dyson sphere", "watts", "technology",
        ),
    },
    {
        "signals": ({"placebo"},),
        "titles": (
            "Placebo", "Placebo analgesia", "Nocebo", "Placebo-controlled study",
            "Randomized controlled trial", "Clinical trial",
        ),
        "context": (
            "placebo", "effect", "expectation", "brain", "pain", "belief",
            "sugar pill", "clinical", "nocebo", "treatment",
        ),
    },
    {
        "signals": ({"yawn", "yawns", "yawning"},),
        "titles": (
            "Yawn", "Emotional contagion", "Mirror neuron", "Thermoregulation",
            "Empathy", "Brain",
        ),
        "context": (
            "yawn", "yawning", "contagious", "brain", "cooling", "oxygen",
            "tiredness", "empathy", "arousal", "theory",
        ),
    },
    {
        "signals": ({"fever", "fevers"},),
        "exclude": {"yellow", "typhoid", "dengue", "rheumatic", "hemorrhagic", "hay"},
        "titles": (
            "Fever", "Pyrogen", "Hypothalamus", "Thermoregulation",
            "Inflammation", "Immune system",
        ),
        "context": (
            "fever", "temperature", "set point", "hypothalamus", "pyrogens",
            "infection", "immune", "heat", "chills", "body",
        ),
    },
    {
        "signals": ({"vaccine", "vaccines", "vaccination"},),
        "titles": (
            "Vaccine", "Immunization", "Adaptive immune system", "Antigen",
            "Antibody", "Messenger RNA",
        ),
        "context": (
            "vaccine", "immune system", "antigen", "antibodies", "memory cells",
            "immune response", "mRNA", "injection", "prevention", "pathogen",
        ),
    },
    {
        "signals": ({"hiccup", "hiccups"},),
        "titles": (
            "Hiccup", "Diaphragm", "Vagus nerve", "Phrenic nerve", "Spasm",
            "Charles Osborne (farmer)",
        ),
        "context": (
            "hiccup", "hiccups", "diaphragm", "spasm", "reflex", "nerve",
            "breath", "lungs", "carbon dioxide", "breath-holding",
        ),
    },
    {
        "signals": ({"gene"}, {"therapy"}),
        "titles": (
            "Gene therapy", "Viral vector", "Gene delivery", "CRISPR",
            "Somatic cell", "Genetic engineering",
        ),
        "context": (
            "gene therapy", "vector", "virus", "DNA", "cells", "protein",
            "genetic disorder", "treatment", "disease", "editing",
        ),
    },
    {
        "signals": ({"diabetes"},),
        "titles": (
            "Type 1 diabetes", "Diabetes", "Insulin", "Pancreas",
            "Islets of Langerhans", "Artificial pancreas",
        ),
        "context": (
            "type 1 diabetes", "diabetes", "insulin", "pancreas", "beta cells",
            "immune", "glucose", "cure", "transplant", "blood sugar",
        ),
    },
    {
        "signals": ({"crow", "crows", "raven", "ravens"}, {"face", "faces", "recognize", "remember", "human"}),
        "titles": (
            "Corvus", "American crow", "New Caledonian crow", "Bird intelligence",
            "Corvidae", "Common raven",
        ),
        "context": (
            "crow", "crows", "face", "recognize", "memory", "brain", "birds",
            "corvid", "raven", "people", "danger",
        ),
    },
    {
        "signals": ({"birds", "bird"}, {"migratory", "migration", "navigate", "find", "way"}),
        "titles": (
            "Bird migration", "Animal navigation", "Magnetoreception",
            "Cryptochrome", "V formation", "Bird vision",
        ),
        "context": (
            "migration", "birds", "magnetic field", "stars", "sun", "compass",
            "navigation", "magnetoreception", "flight", "instinct",
        ),
    },
    {
        "signals": ({"extinction"}, {"de"}),
        "titles": (
            "De-extinction", "Cloning", "Woolly mammoth", "Passenger pigeon",
            "CRISPR", "Colossal Biosciences",
        ),
        "context": (
            "de-extinction", "extinct", "cloning", "DNA", "mammoth",
            "passenger pigeon", "gene editing", "revive", "species", "genome",
        ),
    },
    {
        "signals": ({"bat", "bats"}, {"see", "dark", "echolocation"}),
        "titles": (
            "Bat", "Animal echolocation", "Microbat", "Megabat",
            "Echolocation", "Hearing",
        ),
        "context": (
            "bat", "bats", "echolocation", "sound", "hearing", "night",
            "insects", "dark", "eyes", "sonar",
        ),
    },
)
_RESEARCH_STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "in", "on", "at", "to", "for", "with",
    "from", "by", "as", "is", "are", "was", "were", "be", "been", "being", "it",
    "its", "this", "that", "these", "those", "into", "than", "then", "so", "such",
    "can", "could", "may", "might", "will", "would", "should", "you", "your",
    "we", "our", "they", "their", "he", "she", "his", "her", "i", "my", "me",
}


def _wikipedia_get(params: dict[str, Any]) -> dict[str, Any]:
    try:
        import requests
    except ImportError as exc:
        raise RuntimeError(
            "The requests package is missing. Run: python -m pip install -r requirements.txt"
        ) from exc

    headers = {"User-Agent": "ViralShotAI/2.0 (Windows CLI; Wikipedia research)"}
    last_error = "Wikipedia request failed"
    for attempt in range(WIKIPEDIA_ATTEMPTS):
        try:
            response = requests.get(
                WIKIPEDIA_API_URL,
                params=params,
                headers=headers,
                timeout=(15, 45),
            )
        except requests.RequestException as exc:
            last_error = f"Wikipedia network error: {type(exc).__name__}"
            if attempt + 1 < WIKIPEDIA_ATTEMPTS:
                time.sleep(min(8.0, 1.2 * (attempt + 1)))
                continue
            raise RuntimeError(last_error) from exc

        if response.status_code == 200:
            try:
                payload = response.json()
            except ValueError as exc:
                last_error = "Wikipedia returned invalid JSON"
                if attempt + 1 < WIKIPEDIA_ATTEMPTS:
                    time.sleep(min(8.0, 1.2 * (attempt + 1)))
                    continue
                raise RuntimeError(last_error) from exc
            if not isinstance(payload, dict):
                raise RuntimeError("Wikipedia returned an unexpected response")
            if isinstance(payload.get("error"), dict):
                code = str(payload["error"].get("code") or "unknown")
                raise RuntimeError(f"Wikipedia API error: {code}")
            return payload

        if response.status_code in (429, 500, 502, 503, 504):
            last_error = f"Wikipedia returned HTTP {response.status_code}"
            if attempt + 1 < WIKIPEDIA_ATTEMPTS:
                retry_after = response.headers.get("Retry-After")
                try:
                    wait = float(retry_after) if retry_after else 0.0
                except ValueError:
                    wait = 0.0
                wait = min(max(wait, 1.5 * (attempt + 1)), 20.0)
                time.sleep(wait)
                continue
            raise RuntimeError(last_error)

        raise RuntimeError(f"Wikipedia returned HTTP {response.status_code}")

    raise RuntimeError(last_error)


def _research_tokens(text: str) -> list[str]:
    tokens: list[str] = []
    for raw in re.findall(r"[a-z]+", text.casefold()):
        if raw in _RESEARCH_STOPWORDS or len(raw) < 2:
            continue
        if len(raw) > 4 and raw.endswith("ies"):
            raw = raw[:-3] + "y"
        elif (
            len(raw) > 3
            and raw.endswith("s")
            and not raw.endswith(("ss", "us", "is"))
        ):
            raw = raw[:-1]
        if raw not in tokens:
            tokens.append(raw)
    return tokens


def _truncate_text(text: str, limit: int) -> str:
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    cut = text[:limit]
    floor = int(limit * 0.78)
    for marker in ("\n\n", ". ", ".\n", "\n"):
        position = cut.rfind(marker, floor)
        if position > 0:
            end = position + 1 if marker == ". " else position
            return cut[:end].rstrip()
    return cut.rstrip()


def _source_excerpt(text: str, context: str, limit: int) -> str:
    """Keep the lead plus the sections most relevant to the topic and its concept expansion."""
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    parts = re.split(r"(?m)^== ([^=\n]+?) ==\s*$", text)
    if len(parts) < 3:
        return _truncate_text(text, limit)
    intro = parts[0].strip()
    blocks: list[tuple[str, str]] = []
    for index in range(1, len(parts), 2):
        heading = parts[index].strip()
        body = parts[index + 1].strip() if index + 1 < len(parts) else ""
        if body:
            blocks.append((heading, f"== {heading} ==\n{body}"))
    if not blocks:
        return _truncate_text(text, limit)
    if len(intro) >= limit - 300:
        return _truncate_text(intro, limit)

    context_tokens = _research_tokens(context)
    context_phrases = [
        re.sub(r"\s+", " ", phrase.strip().casefold())
        for phrase in context.split(",")
        if phrase.strip()
    ]
    ignored_headings = {
        "see also", "references", "external links", "further reading", "notes",
        "citations", "bibliography", "sources", "footnotes",
    }

    def block_score(block: tuple[str, str]) -> float:
        heading, content = block
        heading_low = heading.casefold()
        if any(term in heading_low for term in ignored_headings):
            return -10.0
        low = content.casefold()
        heading_hits = sum(5.0 for token in context_tokens if token in heading_low)
        phrase_bonus = sum(
            6.0
            for phrase in context_phrases
            if " " in phrase and phrase in heading_low
        )
        body_hits = sum(min(3, low.count(token)) for token in context_tokens)
        return float(heading_hits + phrase_bonus + body_hits)

    budget = limit - len(intro)
    # Do not let one huge section crowd every other relevant section out of the excerpt.
    block_cap = max(900, int(budget * 0.72))
    selected: dict[int, str] = {}
    used = 0
    scored = sorted(
        ((block_score(block), index, block) for index, block in enumerate(blocks)),
        key=lambda item: (-item[0], item[1]),
    )
    for score, index, (_, block) in scored:
        if score <= 0:
            continue
        available = min(budget - used - 2, block_cap)
        if available < 400:
            continue
        if len(block) <= available:
            selected[index] = block
            used += len(block) + 2
        elif available >= 900:
            piece = _truncate_text(block, available)
            if len(piece) >= 400:
                selected[index] = piece
                used += len(piece) + 2
    if used < budget * 0.55:
        for index, (_, block) in enumerate(blocks):
            if index in selected:
                continue
            available = min(budget - used - 2, block_cap)
            if available < 400:
                break
            if len(block) <= available:
                selected[index] = block
                used += len(block) + 2
            else:
                piece = _truncate_text(block, available)
                if len(piece) >= 400:
                    selected[index] = piece
                    used += len(piece) + 2
                break
    pieces = [intro, *(selected[index] for index in sorted(selected))]
    return "\n\n".join(pieces)[:limit].strip()


_QUESTION_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "of", "in", "on", "at", "to", "for",
    "with", "from", "by", "as", "is", "are", "was", "were", "be", "been", "being",
    "it", "its", "this", "that", "these", "those", "into", "than", "then", "so",
    "such", "can", "could", "may", "might", "will", "would", "should", "do",
    "does", "did", "done", "why", "what", "how", "when", "where", "which", "who",
    "whom", "whose", "if", "you", "your", "we", "our", "they", "their", "there",
    "have", "has", "had", "happen", "happens", "happened", "us", "me", "my", "i",
    "about", "some", "any", "more", "most", "much", "many", "really", "actually",
    "cause", "causes", "caused", "make", "makes", "made", "get", "gets", "got",
    "become", "becomes", "change", "changes", "changed", "grow", "grows", "work",
    "works", "use", "uses", "used", "begin", "begins", "began", "scientists",
}
_REJECT_SEARCH_TITLE = re.compile(
    r"(\(\s*(?:film|movie|tv series|television series|miniseries|album|song|single|"
    r"band|novel|book|video game|comics|comic book|character|disambiguation|"
    r"soundtrack|episode|franchise|film series|television program|tv program|play|"
    r"musical|opera)\s*\)|"
    r"\b(?:film|movie|album|song|single|band|novel|fiction|fictional|tv series|"
    r"television series|video game|comic book|soundtrack|disambiguation|film series|"
    r"franchise|television program|discography)\b)",
    re.IGNORECASE,
)
_REJECT_SEARCH_CONTENT = re.compile(
    r"\b(box office|starring|directed by|film director|superhero|marvel|dc comics|"
    r"comic book|television series|tv series|web series|video game|animated series|"
    r"anime series|record label|song by|album by|studio album|rock band|boy band|"
    r"software framework|web framework|javascript framework|fictional character|"
    r"soap opera|reality show|disambiguation|science fiction film|horror film|"
    r"action film|comedy film|drama film|bollywood|hindi-language film|"
    r"television sitcom|anime television|front-end framework|file transfer|"
    r"software library|python library|software tool|package manager|"
    r"season \d+|television episode|documentary film|documentary television|"
    r"public library|library in|building in|stargate)\b",
    re.IGNORECASE,
)
_SOFT_BAD_SEARCH_CONTENT = re.compile(
    r"\b(film|movie|fiction|fictional|novel|book|album|song|single|band|television|"
    r"tv|actor|actress|singer|rapper|musician|footballer|cricketer|politician|"
    r"playwright|comic|anime|manga|documentary)\b",
    re.IGNORECASE,
)
_DOMAIN_HINTS: tuple[tuple[str, set[str], tuple[str, ...]], ...] = (
    (
        "astronomy",
        {
            "space", "universe", "galaxy", "galaxies", "star", "stars", "stellar",
            "sun", "moon", "planet", "planets", "quasar", "quasars", "nebula",
            "asteroid", "asteroids", "comet", "comets", "orbit", "orbits", "rocket",
            "rockets", "nasa", "telescope", "telescopes", "cosmic", "cosmos",
            "exoplanet", "exoplanets", "supernova", "supernovae", "neutron", "pulsar",
            "magnetar", "mars", "venus", "neptune", "jupiter", "saturn", "mercury",
            "uranus", "pluto", "europa", "meteor", "meteors", "satellite",
            "satellites", "astronaut", "astronauts", "astronomy", "astrophysics",
            "observable", "wormhole", "wormholes", "black", "hole", "holes",
            "interstellar", "intergalactic", "celestial", "gravity", "relativity",
            "spacetime", "vacuum", "matter",
        },
        (
            "astronomy", "space", "star", "galaxy", "universe", "orbit", "gravity",
            "telescope", "planet", "sun", "earth",
        ),
    ),
    (
        "neuroscience",
        {
            "brain", "memory", "memories", "mind", "consciousness", "sleep", "dream",
            "dreams", "yawn", "yawns", "tickle", "placebo", "synesthesia", "voice",
            "inner", "vu", "deja", "psychology", "perception",
        },
        (
            "brain", "neurons", "memory", "sleep", "psychology", "neuroscience",
            "consciousness", "perception",
        ),
    ),
    (
        "medicine",
        {
            "vaccine", "vaccines", "immune", "fever", "diabetes", "transplant",
            "organs", "organ", "gene", "therapy", "microbiome", "dna", "hiccups",
            "stomach", "bone", "bones", "fracture", "health", "disease", "cancer",
            "virus", "bacteria", "antibiotic", "antibiotics", "blood", "heart",
        },
        (
            "medicine", "human body", "cells", "disease", "immune", "health",
            "treatment", "body",
        ),
    ),
    (
        "earth science",
        {
            "ocean", "volcano", "volcanoes", "earthquake", "earthquakes", "tectonic",
            "tectonics", "plate", "plates", "ice", "glacier", "glaciers", "climate",
            "greenhouse", "lightning", "sky", "tsunami", "hurricane", "ozone",
            "supervolcano", "yellowstone", "ring", "dead", "sea", "salty", "weather",
            "atmosphere", "river", "rain", "eruption", "erupt",
            "geology", "fossil", "fossils", "magma", "lava", "crust", "mantle",
        },
        (
            "earth science", "Earth", "ocean", "atmosphere", "climate", "geology",
            "weather", "crust", "temperature",
        ),
    ),
    (
        "biology",
        {
            "octopus", "octopuses", "chameleon", "chameleons", "firefly", "fireflies",
            "whale", "whales", "shark", "sharks", "crow", "crows", "fungus", "fungi",
            "bird", "birds", "frog", "frogs", "bat", "bats", "spider", "spiders",
            "plant", "plants", "leaf", "leaves", "coral", "jellyfish", "tardigrade",
            "tardigrades", "bioluminescence", "extinction", "regenerate", "limbs",
            "ant", "ants", "tree", "trees", "cell", "cells", "evolution", "species",
            "animals", "animal", "nature", "photosynthesis", "life", "organism",
            "organisms", "goosebumps", "age", "aging", "ageing",
        },
        (
            "biology", "cells", "evolution", "species", "organism", "DNA", "animals",
            "plants", "life",
        ),
    ),
    (
        "physics",
        {
            "quantum", "entanglement", "atom", "atoms", "molecule", "molecules",
            "nuclear", "fusion", "laser", "lasers", "battery", "batteries",
            "superconductivity", "antimatter", "higgs", "boson", "graphene", "collider",
            "qubit", "qubits", "computer", "gps", "magnet", "magnets", "magnetism",
            "electricity", "energy", "panel", "panels", "solar", "reactor", "radiation",
            "temperature", "cold", "heat", "sound", "wave", "waves", "force",
            "friction", "light", "speed", "electron", "proton", "particle", "particles",
            "absolute", "zero",
        },
        (
            "physics", "energy", "particles", "quantum", "force", "light", "matter",
            "experiment",
        ),
    ),
    (
        "history",
        {
            "ancient", "pyramids", "romans", "library", "alexandria", "plague", "flood",
            "chernobyl", "carrington", "eratosthenes", "antikythera", "dancing",
            "summer", "molasses", "1518", "1888", "1919",
        },
        ("history", "ancient", "century", "people", "event", "year", "historical"),
    ),
)


def _plain_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in normalized if not unicodedata.combining(ch))


def _topic_words(text: str) -> list[str]:
    return re.findall(r"[a-z]+", _plain_text(text).casefold())


def _topic_content_words(topic: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", _plain_text(topic).casefold())
    kept = [
        word
        for word in words
        if word not in _QUESTION_STOPWORDS and not word.isdigit()
    ]
    return kept or words


def _domain_hint(topic: str) -> tuple[str, tuple[str, ...]]:
    words = set(_topic_words(topic))
    for hint, triggers, context in _DOMAIN_HINTS:
        if words & triggers:
            return hint, context
    return "", ()


def _research_plan(topic: str) -> tuple[list[str], str, str]:
    tokens = set(_topic_words(topic))
    titles: list[str] = []
    contexts: list[str] = []
    for rule in _RESEARCH_RULES:
        if tokens & rule.get("exclude", set()):
            continue
        if all(tokens & signal for signal in rule["signals"]):
            for title in rule["titles"]:
                if title not in titles:
                    titles.append(title)
            for term in rule["context"]:
                if term not in contexts:
                    contexts.append(term)
    hint, domain_context = _domain_hint(topic)
    for term in domain_context:
        if term not in contexts:
            contexts.append(term)
    context = ", ".join([topic, *contexts])
    return titles, context, hint


def _wikipedia_search(query: str, limit: int = 8) -> list[tuple[str, str]]:
    search = _wikipedia_get(
        {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "format": "json",
            "utf8": 1,
            "srlimit": limit,
            "srprop": "snippet",
        }
    )
    results = search.get("query", {}).get("search", [])
    if not isinstance(results, list):
        return []
    items: list[tuple[str, str]] = []
    seen: set[str] = set()
    for item in results:
        if not isinstance(item, dict):
            continue
        title = item.get("title")
        if not isinstance(title, str) or not title.strip():
            continue
        title = title.strip()
        if title.casefold() in seen:
            continue
        seen.add(title.casefold())
        snippet = re.sub(r"<[^>]+>", "", str(item.get("snippet", "")))
        snippet = re.sub(r"\s+", " ", html.unescape(snippet)).strip()
        items.append((title, snippet))
    return items


def _wikipedia_search_titles(query: str, limit: int = 6) -> list[str]:
    return [title for title, _ in _wikipedia_search(query, limit)]


def _contains_research_token(token: str, tokens: set[str]) -> bool:
    if token in tokens:
        return True
    if len(token) < 3:
        return False
    return any(
        len(candidate) - len(token) <= 4 and candidate.startswith(token)
        for candidate in tokens
    )


def _is_rejected_search_result(title: str, snippet: str) -> bool:
    plain_title = _plain_text(title)
    plain_snippet = _plain_text(snippet)
    if _REJECT_SEARCH_TITLE.search(plain_title):
        return True
    return bool(_REJECT_SEARCH_CONTENT.search(plain_snippet))


def _score_search_result(
    title: str,
    snippet: str,
    topic_tokens: list[str],
    phrase: str,
    query_index: int,
    result_index: int,
) -> tuple[float, int]:
    title_tokens = set(_research_tokens(title))
    snippet_tokens = set(_research_tokens(snippet))
    title_hits = sum(
        1 for token in topic_tokens if _contains_research_token(token, title_tokens)
    )
    snippet_hits = sum(
        1 for token in topic_tokens if _contains_research_token(token, snippet_tokens)
    )
    title_text = _plain_text(title).casefold()
    score = title_hits * 5.0 + snippet_hits * 1.5
    if phrase and phrase in title_text:
        score += 4.0
    if title_text.startswith("list of "):
        score -= 3.0
    score += max(0.0, 2.5 - 0.25 * result_index)
    score += max(0.0, 1.0 - 0.5 * query_index)
    if _SOFT_BAD_SEARCH_CONTENT.search(_plain_text(snippet)):
        score -= 8.0
    return score, title_hits + snippet_hits


def _research_search_queries(topic: str, hint: str) -> list[str]:
    content = " ".join(_topic_content_words(topic))
    queries: list[str] = []
    if content:
        if hint:
            queries.append(f"{content} {hint}")
        queries.append(content)
    core = re.sub(r"[?!.]+$", "", topic.strip()).strip()
    if core:
        queries.append(core)
    unique: list[str] = []
    seen: set[str] = set()
    for query in queries:
        key = query.casefold()
        if query and key not in seen:
            seen.add(key)
            unique.append(query)
    return unique[:3]


def _search_research_titles(topic: str, hint: str, limit: int = 8) -> list[str]:
    topic_tokens = _research_tokens(" ".join(_topic_content_words(topic)))
    if not topic_tokens:
        topic_tokens = _research_tokens(topic)
    phrase = " ".join(_topic_content_words(topic))
    scored: list[tuple[float, int, int, str]] = []
    fallback: list[tuple[float, int, int, str]] = []
    seen: set[str] = set()
    for query_index, query in enumerate(_research_search_queries(topic, hint)):
        if query_index > 0:
            time.sleep(WIKIPEDIA_PAUSE_SECONDS)
        try:
            results = _wikipedia_search(query, limit=8)
        except RuntimeError as exc:
            print(f"      Wikipedia search failed ({exc}); continuing.", flush=True)
            continue
        for result_index, (title, snippet) in enumerate(results):
            key = title.casefold()
            if key in seen:
                continue
            seen.add(key)
            if _is_rejected_search_result(title, snippet):
                continue
            score, overlap = _score_search_result(
                title, snippet, topic_tokens, phrase, query_index, result_index
            )
            if overlap > 0:
                scored.append((score, query_index, result_index, title))
            else:
                fallback.append(
                    (
                        -1.0 - 0.5 * query_index - 0.01 * result_index,
                        query_index,
                        result_index,
                        title,
                    )
                )
        if len(scored) >= limit:
            break
    pool = scored if scored else fallback
    pool.sort(key=lambda item: (-item[0], item[1], item[2]))
    titles: list[str] = []
    for _, _, _, title in pool:
        if title not in titles:
            titles.append(title)
        if len(titles) >= limit:
            break
    return titles


def fetch_research(topic: str, cache_path: Path) -> Research:
    cached = read_json(cache_path)
    if (
        isinstance(cached, dict)
        and cached.get("version") == RESEARCH_VERSION
        and cached.get("topic", "").casefold() == topic.casefold()
    ):
        raw_sources = cached.get("sources")
        if isinstance(raw_sources, list):
            sources = [
                Source(str(item["title"]), str(item["url"]), str(item["text"]))
                for item in raw_sources
                if isinstance(item, dict)
                and item.get("title")
                and item.get("url")
                and str(item.get("text", "")).strip()
            ]
            if sources:
                print("      Using cached Wikipedia research.", flush=True)
                return Research(topic, sources)

    print("      Researching Wikipedia sources...", flush=True)
    preferred_titles, context, hint = _research_plan(topic)
    candidate_titles = list(preferred_titles)
    if len(candidate_titles) < 4:
        found = _search_research_titles(topic, hint, limit=MAX_RESEARCH_SOURCES)
        for title in found:
            if title not in candidate_titles:
                candidate_titles.append(title)
            if len(candidate_titles) >= MAX_RESEARCH_SOURCES:
                break
        if not candidate_titles:
            raise RuntimeError(f"No Wikipedia source text found for '{topic}'.")

    sources: list[Source] = []
    seen_titles: set[str] = set()
    total_characters = 0
    for index, title in enumerate(candidate_titles):
        if len(sources) >= MAX_RESEARCH_SOURCES:
            break
        remaining = MAX_RESEARCH_CHARACTERS - total_characters
        if remaining < 1200:
            break
        if index > 0:
            time.sleep(WIKIPEDIA_PAUSE_SECONDS)
        try:
            pages_payload = _wikipedia_get(
                {
                    "action": "query",
                    "prop": "extracts|info",
                    "explaintext": 1,
                    "inprop": "url",
                    "titles": title,
                    "format": "json",
                    "utf8": 1,
                    "redirects": 1,
                }
            )
        except RuntimeError as exc:
            print(f"      Skipped '{title}' ({exc}).", flush=True)
            continue
        pages = pages_payload.get("query", {}).get("pages", {})
        if not isinstance(pages, dict):
            continue
        for page in pages.values():
            if not isinstance(page, dict) or page.get("missing") is not None:
                continue
            resolved_title = str(page.get("title", "")).strip()
            raw_text = re.sub(r"\n{3,}", "\n\n", str(page.get("extract", ""))).strip()
            if not resolved_title or not raw_text or resolved_title.casefold() in seen_titles:
                continue
            if _REJECT_SEARCH_TITLE.search(_plain_text(resolved_title)):
                print(f"      Skipped media/fiction page '{resolved_title}'.", flush=True)
                continue
            url = str(page.get("fullurl") or "").strip()
            if not url:
                url = f"https://en.wikipedia.org/wiki/{quote(resolved_title.replace(' ', '_'))}"
            limit = min(MAX_SOURCE_CHARACTERS, remaining)
            # Keep the whole short article (e.g. body composition) and trim long ones by section.
            excerpt = raw_text if len(raw_text) <= limit else _source_excerpt(raw_text, context, limit)
            if not excerpt:
                continue
            seen_titles.add(resolved_title.casefold())
            sources.append(Source(resolved_title, url, excerpt))
            total_characters += len(excerpt)
            print(f"      Source: {resolved_title} ({len(excerpt):,} chars)", flush=True)
            break

    if not sources:
        raise RuntimeError(f"No Wikipedia source text found for '{topic}'.")

    research = Research(topic, sources)
    write_json(
        cache_path,
        {"version": RESEARCH_VERSION, **research_to_dict(research)},
    )
    return research


def _research_text(research: Research) -> str:
    return "\n\n".join(
        f"SOURCE: {source.title}\nURL: {source.url}\n{source.text}"
        for source in research.sources
    )


def _prompt_research_text(
    research: Research, max_sources: int = 4, max_chars: int = 5600
) -> str:
    """Keep the script prompt compact: top sources, trimmed excerpts."""
    parts: list[str] = []
    for source in research.sources[:max_sources]:
        text = (
            source.text
            if len(source.text) <= max_chars
            else _truncate_text(source.text, max_chars)
        )
        parts.append(f"SOURCE: {source.title}\nURL: {source.url}\n{text}")
    return "\n\n".join(parts)


def _beat_structure(clips: int) -> str:
    if clips == 4:
        return (
            "- Scene 1 (Hook + stakes): start with the exact top hook, then one punchy line that makes the stakes "
            "personal or shows why the answer matters. Never open with a definition or generic context.\n"
            "- Scene 2 (Escalation): reveal the first surprising mechanism or fact, with one concrete sourced detail "
            "or number; end on a line that opens a new question.\n"
            "- Scene 3 (Twist): deliver the deeper turn, counterintuitive detail, or scale shift that changes how the "
            "viewer sees scene 2; end by pulling the viewer toward the payoff.\n"
            "- Scene 4 (Payoff + loop): answer the opening question clearly and satisfyingly, then finish with a "
            "complete, natural sentence that echoes the opening hook so the video loops cleanly."
        )
    if clips == 3:
        return (
            "- Scene 1 (Hook + stakes): the exact top hook plus one punchy line that makes the answer matter. Never open with a definition.\n"
            "- Scene 2 (Escalation + twist): the key mechanism plus one counterintuitive detail or scale shift; end by pulling toward the payoff.\n"
            "- Scene 3 (Payoff + loop): answer the opening question clearly, then end with a complete, natural sentence that echoes the hook."
        )
    return (
        "- Scene 1 (Hook + stakes): the exact top hook plus one punchy line that makes the answer matter. Never open with a definition.\n"
        f"- Scenes 2-{clips - 2} (Escalation): each scene adds a specific sourced fact, number, or cause-and-effect turn; "
        "end each on a line that pulls the viewer forward.\n"
        f"- Scene {clips - 1} (Twist): the counterintuitive turn or scale shift that changes how the viewer sees the earlier facts.\n"
        f"- Scene {clips} (Payoff + loop): answer the opening question clearly, then end with a complete, natural sentence that echoes the hook."
    )


def _script_prompt(topic: str, clips: int, research: Research) -> list[dict[str, str]]:
    words_per_scene = max(16, round(TARGET_NARRATION_WORDS / clips))
    scene_low = max(12, TARGET_NARRATION_LOW // clips)
    scene_high = max(scene_low + 1, round(TARGET_NARRATION_HIGH / clips))
    sentence_low = max(5, round(scene_low / 3))
    sentence_high = max(sentence_low + 1, round(scene_high / 3))
    beat_structure = _beat_structure(clips)
    return [
        {
            "role": "system",
            "content": (
                "You write accurate, high-retention YouTube Shorts scripts using only supplied "
                "research. Work efficiently and keep reasoning brief. Return only one valid "
                "JSON object in your final content, with no markdown or commentary."
            ),
        },
        {
            "role": "user",
            "content": f"""Create a high-retention YouTube Short that explains this topic:
{topic}

WIKIPEDIA SOURCE TEXT (most relevant sources):
{_prompt_research_text(research)}

Return strict JSON with exactly this shape:
{{
  "title": "catchy factual title",
  "alternative_titles": ["alternative 1", "alternative 2", "alternative 3"],
  "description": "short engaging factual description",
  "hashtags": ["#tag1", "#tag2", "#tag3", "#tag4", "#tag5"],
  "hooks": [
    {{"text": "Why does ...?", "score": 95}},
    {{"text": "What ...?", "score": 90}},
    {{"text": "How ...?", "score": 87}},
    {{"text": "You ...", "score": 84}},
    {{"text": "Your ...", "score": 80}}
  ],
  "scenes": [
    {{"narration": "short spoken sentences", "keywords": ["footage keyword", "backup footage", "third backup"]}}
  ]
}}
Every scene object must use the exact keys "narration" and "keywords".

ACCURACY AND FOCUS:
- Use only facts explicitly stated in the Wikipedia source text. Do not add outside facts, dates, or numbers. Do not mention Wikipedia or the sources.
- Never overstate or oversimplify a fact. Keep caveats that matter: say "most" instead of "all" when the source does, and if different parts of the topic have different origins, say which is which. Titles, hooks, and narration must all be accurate. When you state a number of items, name them all correctly; if only some share an origin or trait, say which ones. Avoid vague quantifiers and absolute words like "almost everything", "nothing heavier", or "only" when the source names exceptions or specifics. Never add sweeping exclusivity phrases such as "and only that", "nothing else", or "that's it" unless the source states them. Use only numbers, timescales, and sizes stated in the source text; convert scientific notation carefully (for example, 7×10^27 means 7 followed by 27 zeros, never "seven trillion"), and never guess how long something took. Every hook must be literally true on its own; never invent, round, or exaggerate a statistic.
- Treat the topic as the video's central question. Every scene must directly explain, escalate, or pay off that topic. Ignore tangential material (biographies of scientists, publication years, history-of-science asides, table trivia, or unrelated sections), even if it appears in the research.
- If the sources cover several angles, pick the 3-4 most surprising, concrete facts that directly answer the topic and build the story around them.

PACKAGING (how the Short earns the click and the rewatch):
- Title: catchy, accurate, 45-70 characters, front-load the main keyword and curiosity; no clickbait, no ALL CAPS, no emojis.
- alternative_titles: exactly 3 distinct alternatives in the same style.
- description: one or two tight factual sentences (about 120-220 characters) that sell the payoff without giving away the full answer; include the main keyword naturally; do not put hashtags in the description.
- hashtags: exactly 5 tags with no spaces: 2-3 broad (#science, #space, #shorts) and 2-3 specific to the topic, CamelCase for multi-word tags, no duplicates.

HOOKS (the first 2 seconds decide whether viewers stay):
- Exactly 5 distinct candidate hooks, each scored 0-100 and sorted highest score first. Every hook must be at most 10 words.
- The highest-scoring hook (hooks[0]) MUST be an open-ended curiosity question starting with What, Why, How, Which, Who, Where, or When and ending with "?". Point it at the topic's central mystery or payoff, not a side detail. Make it specific and punchy out loud, never stiff or bookish.
- The other four hooks should be punchy open loops too: curiosity questions, or direct lines starting with "You ", "Your ", or "Imagine you ". Avoid greetings and filler like "Did you know", "Here's why", "Have you ever wondered", or "Scientists say". Never use clickbait or a claim the research does not support.
- Every hook must work as the spoken opening line of scene 1, with the rest of scene 1 reading naturally after it.
- Do not answer the hook immediately: create an information gap that pays off near the end.
- Scene 1 narration must begin with the exact text of hooks[0].

RETENTION STRUCTURE (exactly {clips} scenes):
{beat_structure}

SPOKEN STYLE AND LENGTH:
- Spoken style: direct second person, natural conversational English, punchy {sentence_low}-{sentence_high} word sentences, vivid concrete images. No filler or clichés such as "here's the twist", "but wait", "mind-blowing", "you won't believe", "in conclusion", or "let's dive in".
- Use a striking sourced number or scale when one is available, written the way a narrator would say it. Prefer 2-4 specific sourced facts over many vague statements.
- SENTENCE COUNT: every scene MUST contain exactly 3 sentences (scene 1: the hook question plus 2 more sentences). Each sentence should be about {sentence_low}-{sentence_high} words. Do not write two-sentence scenes; short scenes are the main reason scripts miss the word target.
- Narration MUST total 100-130 words and take roughly 35-45 seconds to speak. Target 104-116 words total, aiming for about 110. For {clips} scenes that is about {scene_low}-{scene_high} words per scene (about {words_per_scene}). If you are under 104 words, add one concrete sourced detail; if over 116, cut filler. Count every spoken word before answering.
- HARD WORD BUDGET: every scene MUST be {scene_low}-{scene_high} words (scene 1 includes the hook in its count). Aim for the middle of that range; never write fewer than {scene_low} or more than {scene_high} words in any scene. If you run long, keep the hook, one key fact per middle scene, and the final answer plus loop; cut adjectives, extra examples, and repeated ideas.

FOOTAGE KEYWORDS (every keyword becomes its own background shot):
- Every scene needs 2-3 distinct, literal, filmable English stock-footage search phrases, each 2-3 words, ordered the way the narration unfolds. Every keyword in a scene must show a different real subject or story beat — never synonyms or variations of one generic shot. Across the whole script use {clips * 2}-{clips * 3} unique keywords; no keyword may appear twice.
- Map keywords to the narration's concrete subjects. Use visuals stock libraries actually have:
  - Space: "earth from space", "moon surface", "sun surface", "solar flare", "star explosion", "supernova explosion", "supernova remnant", "black hole animation", "galaxy animation", "telescope observatory", "rocket launch", "satellite orbit", "astronaut spacewalk", "big bang", "star formation nebula".
  - Body and mind: "human body scan", "human skeleton", "human cells", "cell division", "brain neurons", "dna helix", "atom model", "molecule animation".
  - Earth and nature: "lightning storm", "volcano eruption", "lava flow", "deep ocean", "underwater ocean", "glacier ice", "forest waterfall", "ocean waves", "desert dunes", "aurora night sky".
  - Machines and history: "circuit board", "robot arm", "solar panels", "wind turbines", "computer server", "ancient ruins", "stone pyramid", "old sailing ship".
- If the narration mentions the human body, a person, cells, or bones, include a literal human/body visual such as "human body scan", "human cells", or "human skeleton". If it mentions stars forming or burning, include "sun surface", "solar flare", or "star formation nebula". If it mentions a stellar explosion, include "supernova explosion". If it mentions planets or Earth, include "earth from space". If it mentions atoms or elements, include "atom model"; never write element names.
- Footage keywords must be plain, everyday visual nouns, not scientific jargon or abstract multi-concept descriptions. No element names (hydrogen, oxygen, carbon, iron), no abbreviations, no single-letter words, and no abstract processes. Bad/abstract keywords that are forbidden: "gravity force field", "force field", "stellar core collapse", "massive star death", "core collapse", "collapse animation", "cosmic web", "curved spacetime", "spacetime fabric", "space time", "tidal wave abstract", "energy waves", "abstract background", "futuristic technology", "scientific research", "data visualization", "microscopic world", "quantum realm", "cellular process", "invisible force", "invisible particles", "cosmic mystery", "scientific concept", "dark matter", "dark energy", "quantum entanglement", "nuclear fusion", "glowing hydrogen gas", "star core fusion", "spiraling light beams", "scientist explaining", "space background", "quasar image", "galaxy comparison", "distant space", "energy conversion", "fusion process", "luminosity comparison", "active galaxy", "electromagnetic spectrum", "black hole feeding".
- Never name an image, comparison, process, conversion, spectrum, luminosity, or other abstract idea. Say what the camera sees instead (for example "quasar animation", "galaxy animation", "radio telescope", "atom model", "prism light", "black hole animation").
- Do not use generic space filler such as "deep space nebula", "nebula deep space", "space nebula", "cosmic dust clouds", "star field night", or "night sky stars" unless the narration literally talks about that thing.
- Never use keywords centered on text, writing, or teaching props: no "chalkboard", "blackboard", "whiteboard", "paper", "document", "diagram", "chart", "graph", "presentation", "slide", "text", "words", "book", or "classroom". Stock sites return flat, off-topic school clips for those.
- Every keyword must describe something a camera could film as a full-screen cinematic shot with visible motion, light, scale, or texture. Avoid blank backgrounds, tiny floating objects, slides, mockups, and green screens.
- At least one keyword in scene 1 must clearly show the video's subject or the viewer's personal stake, and keywords must be distinct across all scenes.
- Output raw JSON only in the final content; do not use markdown fences.""",
        },
    ]


_KEYWORD_STOPWORDS = {
    "a",
    "an",
    "the",
    "and",
    "or",
    "of",
    "in",
    "on",
    "at",
    "to",
    "for",
    "with",
    "from",
    "by",
}
_GENERIC_FOOTAGE_REQUIREMENTS = {
    "deep space nebula": ("nebula",),
    "nebula deep space": ("nebula",),
    "space nebula": ("nebula",),
    "cosmic dust clouds": ("dust", "cloud"),
    "dust clouds space": ("dust", "cloud"),
    "star field night": ("star field", "night sky"),
    "night sky stars": ("night sky",),
    "night sky silhouette": ("night sky",),
}
_BANNED_FOOTAGE_KEYWORDS = frozenset(
    {
        "gravity force field",
        "force field",
        "stellar core collapse",
        "massive star death",
        "core collapse",
        "collapse animation",
        "cosmic web",
        "cosmic web structure",
        "curved spacetime",
        "curved space",
        "spacetime fabric",
        "space time",
        "space time fabric",
        "tidal wave abstract",
        "energy waves",
        "abstract background",
        "futuristic technology",
        "scientific research",
        "data visualization",
        "microscopic world",
        "quantum realm",
        "cellular process",
        "invisible force",
        "invisible particles",
        "cosmic mystery",
        "scientific concept",
        "dark matter",
        "dark energy",
        "quantum entanglement",
        "nuclear fusion",
        "quantum particles",
        "subatomic particles",
        "gravitational waves",
        "gravity waves",
        "glowing hydrogen gas",
        "star core fusion",
        "spiraling light beams",
        "scientist explaining",
        "space background",
    }
)
# Additional abstraction checks for keywords the model invents beyond the
# explicit banned list (for example "galaxy comparison", "energy conversion",
# "fusion process", "electromagnetic spectrum", "quasar image", "c quasar").
_ABSTRACT_KEYWORD_TOKENS = frozenset(
    {
        "comparison",
        "comparisons",
        "conversion",
        "conversions",
        "process",
        "processes",
        "luminosity",
        "spectrum",
        "spectra",
        "electromagnetic",
        "image",
        "images",
        "imagery",
        "visualization",
        "visualisation",
        "simulation",
        "simulations",
        "abstract",
        "concept",
        "concepts",
        "theory",
        "equation",
        "formula",
        "efficiency",
        "calculation",
        "measurement",
        "analysis",
        "mechanism",
        "overview",
        "stellar",
    }
)
_ABSTRACT_KEYWORD_PHRASES = frozenset(
    {
        "active galaxy",
        "black hole feeding",
        "distant space",
        "space vacuum",
    }
)
# When a keyword is dropped, map the concrete words it mentioned to filmable
# stock searches before falling back to generic narration-aware pools.
_KEYWORD_REPAIR_HINTS: tuple[tuple[frozenset[str], tuple[str, ...]], ...] = (
    (
        frozenset({"quasar", "quasars"}),
        ("quasar animation", "radio telescope", "telescope observatory"),
    ),
    (
        frozenset({"black", "hole", "holes", "accretion", "feeding"}),
        ("black hole animation", "accretion disk", "star cluster"),
    ),
    (
        frozenset({"galaxy", "galaxies"}),
        (
            "galaxy animation",
            "galaxy collision",
            "galaxy merger",
            "telescope observatory",
        ),
    ),
    (
        frozenset({"fusion", "nuclear", "atom", "atoms", "atomic"}),
        ("atom model", "sun surface", "molecule animation"),
    ),
    (
        frozenset(
            {
                "energy",
                "luminosity",
                "brightness",
                "bright",
                "conversion",
                "convert",
                "efficiency",
                "efficient",
                "power",
                "powers",
            }
        ),
        ("sun surface", "prism light", "solar flare", "galaxy collision"),
    ),
    (
        frozenset(
            {
                "spectrum",
                "spectra",
                "electromagnetic",
                "radio",
                "wavelength",
                "wavelengths",
                "light",
                "lights",
                "ray",
                "rays",
                "radiation",
            }
        ),
        ("prism light", "radio telescope", "light rays"),
    ),
    (
        frozenset({"space", "distant", "cosmic", "cosmos", "universe", "interstellar"}),
        ("earth space", "telescope observatory", "star cluster", "galaxy animation"),
    ),
    (
        frozenset({"star", "stars", "stellar", "supernova", "supernovae", "nebula"}),
        ("sun surface", "star formation nebula", "star cluster", "supernova explosion"),
    ),
    (
        frozenset({"sun", "solar"}),
        ("sun surface", "solar flare", "sunset sky"),
    ),
    (
        frozenset({"earth", "planet", "planets", "moon", "mars", "orbit"}),
        ("earth space", "planet rotation", "moon surface", "mars surface"),
    ),
)
# Concrete, filmable replacements used only when a model repeats a keyword or
# supplies fewer than three unique keywords for a scene. Every entry is already
# in normalized 2-3 word form (no stopwords, no banned/abstract phrases).
_FALLBACK_VISUAL_POOLS: dict[str, tuple[str, ...]] = {
    "astronomy": (
        "galaxy animation",
        "earth space",
        "telescope observatory",
        "rocket launch",
        "satellite orbit",
        "astronaut spacewalk",
        "moon surface",
        "sun surface",
        "solar flare",
        "star formation nebula",
        "black hole animation",
        "supernova explosion",
        "supernova remnant",
        "aurora night sky",
        "milky way timelapse",
        "planet rotation",
        "asteroid field",
        "comet night sky",
        "observatory night",
        "solar eclipse",
        "space station orbit",
        "star cluster",
        "lunar surface",
        "mars surface",
        "jupiter rotation",
        "saturn rings",
        "nebula clouds",
        "rocket liftoff",
        "mission control",
        "radio telescope",
        "moon eclipse",
        "galaxy collision",
        "quasar animation",
        "nebula explosion",
    ),
    "earth science": (
        "earth space",
        "volcano eruption",
        "lava flow",
        "ocean waves",
        "underwater ocean",
        "glacier ice",
        "lightning storm",
        "storm clouds",
        "aurora night sky",
        "forest waterfall",
        "river flowing",
        "desert dunes",
        "mountain sunrise",
        "clouds timelapse",
        "rain window",
        "snowfall forest",
        "tornado field",
        "sea cliffs",
        "coral reef",
        "cracked earth",
        "green valley",
        "wildfire smoke",
        "sandstorm desert",
        "iceberg ocean",
        "waterfall rocks",
        "forest fire",
    ),
    "biology": (
        "underwater ocean",
        "coral reef",
        "jellyfish swimming",
        "octopus swimming",
        "bird flock flying",
        "ant colony",
        "green leaves",
        "forest waterfall",
        "human body scan",
        "human cells",
        "cell division",
        "dna helix",
        "brain neurons",
        "microscope laboratory",
        "seedling growing",
        "butterfly flower",
        "bee flower",
        "fish school",
        "whale ocean",
        "shark swimming",
        "snake slithering",
        "frog pond",
        "spider web",
        "mushroom forest",
        "tree canopy",
        "flowers blooming",
        "bird nest",
        "deer forest",
        "lion savanna",
        "moonlit forest",
    ),
    "medicine": (
        "human body scan",
        "human skeleton",
        "human cells",
        "cell division",
        "dna helix",
        "brain neurons",
        "heartbeat monitor",
        "laboratory glassware",
        "microscope laboratory",
        "pills closeup",
        "syringe injection",
        "doctor hospital",
        "xray scan",
        "surgery room",
        "blood cells",
        "thermometer closeup",
        "hospital corridor",
        "ambulance lights",
        "bandage wound",
        "stethoscope doctor",
        "mri machine",
        "running person",
    ),
    "neuroscience": (
        "brain neurons",
        "brain scan",
        "human head silhouette",
        "sleeping person",
        "eye closeup",
        "human brain model",
        "laboratory glassware",
        "microscope laboratory",
        "dna helix",
        "human body scan",
        "people walking",
        "face closeup",
        "hand touch",
        "mirror reflection",
        "clock gears",
        "neon brain",
        "chess player",
        "person meditating",
        "city crowd",
        "puzzle pieces",
    ),
    "physics": (
        "atom model",
        "molecule animation",
        "laboratory glassware",
        "laser beam",
        "prism light",
        "light rays",
        "magnet experiment",
        "circuit board",
        "solar panels",
        "wind turbines",
        "steam turbine",
        "electric sparks",
        "water drops",
        "pendulum swing",
        "newton cradle",
        "telescope observatory",
        "earth space",
        "radio telescope",
        "glass prism",
        "copper wire",
        "steam engine",
        "light bulb",
        "battery terminals",
        "microscope laboratory",
        "satellite orbit",
        "rocket launch",
        "speaker closeup",
        "tuning fork",
    ),
    "history": (
        "ancient ruins",
        "stone pyramid",
        "old sailing ship",
        "old map scroll",
        "candle lantern",
        "clock tower",
        "medieval castle",
        "roman colosseum",
        "ancient temple",
        "museum artifacts",
        "horse carriage",
        "torch fire",
        "stone bridge",
        "city night lights",
        "desert caravan",
        "antique compass",
        "stone statue",
        "wooden ship",
        "vintage train",
        "old factory",
        "military tank",
        "crowd people",
        "fireworks night",
        "soldier marching",
        "wooden cart",
        "castle tower",
    ),
    "": (
        "earth space",
        "telescope observatory",
        "ocean waves",
        "forest waterfall",
        "mountain sunrise",
        "city night lights",
        "clouds timelapse",
        "human body scan",
        "atom model",
        "circuit board",
        "green leaves",
        "underwater ocean",
        "desert dunes",
        "aurora night sky",
        "laboratory glassware",
        "rocket launch",
        "lightning storm",
        "volcano eruption",
        "river flowing",
        "snowfall forest",
        "ancient ruins",
        "old sailing ship",
        "flowers blooming",
        "moon surface",
        "sun surface",
        "human skeleton",
        "human cells",
        "bird flock flying",
        "microscope laboratory",
        "mountain lake",
    ),
}
_NARRATION_VISUAL_HINTS: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = tuple(
    (re.compile(pattern, re.IGNORECASE), visuals)
    for pattern, visuals in (
        (
            r"\b(star|stars|stellar|supernova|supernovae|explode|explodes|exploding|"
            r"explosion|explosions|blast|shockwave|collapse|collapses|collapsing)\b",
            (
                "sun surface",
                "solar flare",
                "supernova explosion",
                "star formation nebula",
                "supernova remnant",
                "telescope observatory",
                "milky way timelapse",
                "galaxy animation",
                "star cluster",
            ),
        ),
        (
            # Do not match "solar masses"; that is stellar physics, not the Sun.
            r"\b(sun|suns|sunlight|sunrise|sunset|daylight|solar "
            r"(?:flare|flares|wind|winds|eclipse|system|corona|storm|storms|"
            r"panel|panels))\b",
            (
                "sun surface",
                "solar flare",
                "sunset sky",
                "ocean sunset",
                "sunflower field",
                "mountain sunrise",
                "clouds timelapse",
            ),
        ),
        (
            r"\b(black hole|black holes|gravity|gravitational|event horizon|"
            r"spacetime|spacetime)\b",
            (
                "black hole animation",
                "galaxy animation",
                "telescope observatory",
                "star cluster",
                "milky way timelapse",
                "earth space",
            ),
        ),
        (
            r"\b(galaxy|galaxies|universe|cosmic|cosmos|nebula|quasar|quasars|"
            r"interstellar|planet|planets|orbit|orbits|moon|mars|jupiter|saturn|"
            r"venus|mercury|neptune|uranus|pluto|asteroid|asteroids|comet|comets|"
            r"satellite|satellites|spacecraft|astronaut|astronauts|space)\b",
            (
                "galaxy animation",
                "earth space",
                "telescope observatory",
                "quasar animation",
                "radio telescope",
                "rocket launch",
                "satellite orbit",
                "moon surface",
                "planet rotation",
                "aurora night sky",
                "mars surface",
                "astronaut spacewalk",
                "observatory night",
                "star cluster",
            ),
        ),
        (
            r"\b(ocean|oceans|sea|seas|tide|tides|underwater|water|marine|fish)\b",
            (
                "ocean waves",
                "underwater ocean",
                "coral reef",
                "fish school",
                "whale ocean",
                "sea cliffs",
                "waterfall rocks",
                "iceberg ocean",
            ),
        ),
        (
            r"\b(earth|atmosphere|climate|weather|cloud|clouds|rain|rains|storm|"
            r"storms|hurricane|tornado|wind|winds)\b",
            (
                "earth space",
                "clouds timelapse",
                "storm clouds",
                "lightning storm",
                "ocean waves",
                "forest waterfall",
                "mountain sunrise",
                "desert dunes",
                "aurora night sky",
            ),
        ),
        (
            r"\b(volcano|volcanoes|volcanic|eruption|eruptions|erupts|lava|magma|"
            r"supervolcano|caldera|ash)\b",
            (
                "volcano eruption",
                "lava flow",
                "volcanic smoke",
                "mountain sunrise",
                "smoke sky",
                "cracked earth",
            ),
        ),
        (
            r"\b(lightning|thunder|electric|electricity|spark|sparks|plasma|"
            r"charge|charged)\b",
            (
                "lightning storm",
                "electric sparks",
                "storm clouds",
                "laboratory glassware",
                "circuit board",
            ),
        ),
        (
            r"\b(light|lights|laser|lasers|beam|beams|ray|rays|rainbow|prism|"
            r"color|colors|colour|bright|glow|glowing|shine|shines|shining)\b",
            (
                "prism light",
                "light rays",
                "laser beam",
                "glass prism",
                "sunset sky",
                "light bulb",
            ),
        ),
        (
            r"\b(atom|atoms|atomic|molecule|molecules|molecular|particle|particles|"
            r"quantum|electron|electrons|proton|protons|neutron|neutrons|nucleus|"
            r"nuclear|fusion|fission|energy|radiation|radioactive|isotope|isotopes|"
            r"element|elements|iron|calcium|oxygen|carbon|hydrogen|helium|nitrogen)\b",
            (
                "atom model",
                "molecule animation",
                "laboratory glassware",
                "microscope laboratory",
                "circuit board",
                "laser beam",
                "sun surface",
                "star formation nebula",
                "electric sparks",
            ),
        ),
        (
            r"\b(cell|cells|cellular|dna|gene|genes|genetic|protein|proteins|"
            r"bacteria|virus|viruses|microbe|microbes|immune|antibody|antibodies|"
            r"vaccine|vaccines|blood)\b",
            (
                "human cells",
                "cell division",
                "dna helix",
                "blood cells",
                "microscope laboratory",
                "laboratory glassware",
                "syringe injection",
                "pills closeup",
            ),
        ),
        (
            r"\b(brain|brains|mind|memory|memories|remember|remembers|neuron|"
            r"neurons|nerve|nerves|think|thinking|thought|thoughts|consciousness|"
            r"dream|dreams|sleep|sleeping|awake)\b",
            (
                "brain neurons",
                "brain scan",
                "human head silhouette",
                "sleeping person",
                "human brain model",
                "face closeup",
                "eye closeup",
                "person meditating",
            ),
        ),
        (
            r"\b(heart|hearts|body|bodies|human|humans|bone|bones|skeleton|muscle|"
            r"muscles|skin|stomach|organ|organs|lung|lungs|liver|kidney|kidneys|"
            r"head|hand|hands|eye|eyes|face|hair)\b",
            (
                "human body scan",
                "human skeleton",
                "human cells",
                "brain neurons",
                "heartbeat monitor",
                "doctor hospital",
                "human head silhouette",
                "face closeup",
                "eye closeup",
                "hand touch",
                "hair closeup",
            ),
        ),
        (
            r"\b(fever|temperature|heat|hot|cold|cool|cooling|freeze|freezes|"
            r"frozen|ice|icy|snow|winter)\b",
            (
                "thermometer closeup",
                "ice crystals",
                "snowfall forest",
                "glacier ice",
                "sweating person",
                "campfire flames",
                "iceberg ocean",
            ),
        ),
        (
            r"\b(bird|birds|crow|crows|raven|ravens|migrate|migrates|migration|"
            r"migratory|flock|flocks|wing|wings|feather|feathers)\b",
            (
                "bird flock flying",
                "bird flying sky",
                "crow perched",
                "bird nest",
                "forest canopy",
            ),
        ),
        (
            r"\b(whale|whales|shark|sharks|dolphin|dolphins|fish|fishes|marine)\b",
            (
                "whale ocean",
                "shark swimming",
                "fish school",
                "underwater ocean",
                "dolphin swimming",
                "coral reef",
            ),
        ),
        (
            r"\b(octopus|octopuses|jellyfish|tardigrade|tardigrades|microbe|"
            r"microbes|microorganism|microorganisms|bacteria|virus|viruses)\b",
            (
                "octopus swimming",
                "jellyfish swimming",
                "microscope laboratory",
                "underwater ocean",
                "coral reef",
            ),
        ),
        (
            r"\b(ant|ants|insect|insects|bee|bees|butterfly|butterflies|spider|"
            r"spiders|wasp|wasps|termite|termites)\b",
            (
                "ant colony",
                "bee flower",
                "butterfly flower",
                "spider web",
                "green leaves",
            ),
        ),
        (
            r"\b(bat|bats|cave|caves|echo|echolocation|sonar)\b",
            (
                "bat flying night",
                "cave interior",
                "moonlit forest",
                "forest night",
                "moon night sky",
            ),
        ),
        (
            r"\b(tree|trees|plant|plants|leaf|leaves|flower|flowers|forest|"
            r"forests|mushroom|mushrooms|fungus|fungi|seed|seeds|root|roots|"
            r"photosynthesis|pollen)\b",
            (
                "forest waterfall",
                "green leaves",
                "tree canopy",
                "flowers blooming",
                "mushroom forest",
                "seedling growing",
                "river flowing",
                "forest sunlight",
            ),
        ),
        (
            r"\b(animal|animals|dog|dogs|cat|cats|deer|lion|lions|elephant|"
            r"elephants|monkey|monkeys|penguin|penguins|turtle|turtles|bear|"
            r"bears|wolf|wolves|horse|horses|insect|insects)\b",
            (
                "deer forest",
                "bird flock flying",
                "puppy playing",
                "cat sleeping",
                "lion savanna",
                "elephant walking",
                "monkey tree",
                "penguin colony",
                "turtle swimming",
            ),
        ),
        (
            r"\b(rocket|rockets|launch|launches|spacecraft|satellite|satellites|"
            r"astronaut|astronauts|mission|missions|nasa|probe|probes|telescope|"
            r"telescopes|observatory|space station)\b",
            (
                "rocket launch",
                "rocket liftoff",
                "satellite orbit",
                "astronaut spacewalk",
                "telescope observatory",
                "observatory night",
                "mission control",
                "space station orbit",
                "moon surface",
                "mars surface",
            ),
        ),
        (
            r"\b(computer|computers|robot|robots|machine|machines|technology|"
            r"digital|internet|network|networks|code|software|algorithm|"
            r"algorithms|artificial intelligence|chip|chips|circuit|cpu|server|"
            r"servers)\b",
            (
                "circuit board",
                "robot arm",
                "computer server",
                "data center",
                "laptop typing",
                "smartphone screen",
                "laboratory glassware",
            ),
        ),
        (
            r"\b(clock|clocks|time|second|seconds|minute|minutes|hour|hours|"
            r"day|days|year|years|century|centuries|watch|watches|tick|ticking)\b",
            (
                "clock gears",
                "hourglass sand",
                "clock tower",
                "wall clock",
                "pendulum swing",
                "sunset sky",
                "calendar pages",
            ),
        ),
        (
            r"\b(earthquake|earthquakes|tectonic|plate|plates|crust|mantle|"
            r"geology|fossil|fossils|rock|rocks|mineral|minerals|diamond|diamonds|"
            r"crystal|crystals|gold|metal|metals)\b",
            (
                "volcano eruption",
                "lava flow",
                "glacier ice",
                "desert dunes",
                "cracked earth",
                "mountain sunrise",
                "rock formation",
                "cave interior",
                "sea cliffs",
            ),
        ),
        (
            r"\b(fire|fires|flame|flames|burn|burns|burning|smoke)\b",
            (
                "campfire flames",
                "fire sparks",
                "bonfire night",
                "wildfire smoke",
                "smoke sky",
                "forest fire",
            ),
        ),
        (
            r"\b(glacier|glaciers|ice|cold|coldest|cool|cooling|frost|arctic|"
            r"antarctic|freezing)\b",
            (
                "glacier ice",
                "ice crystals",
                "snowfall forest",
                "iceberg ocean",
                "frost window",
                "frozen lake",
                "snow mountain",
            ),
        ),
        (
            r"\b(history|ancient|empire|king|queen|war|battle|soldier|army|"
            r"ship|ships|sail|sailed|sailors|pyramid|pyramids|roman|romans|greek|"
            r"greeks|egypt|egyptian|medieval|castle|temple|ruins|city|cities|town|"
            r"village|street|market)\b",
            (
                "ancient ruins",
                "stone pyramid",
                "old sailing ship",
                "medieval castle",
                "ancient temple",
                "old map scroll",
                "city night lights",
                "stone statue",
                "candle lantern",
                "clock tower",
                "horse carriage",
                "crowd people",
            ),
        ),
        (
            r"\b(food|eat|eats|eating|hunger|hungry|digest|digestion|meal|meals|"
            r"sugar|glucose|insulin|fat)\b",
            (
                "fresh vegetables",
                "cooking food",
                "human body scan",
                "pills closeup",
                "running person",
                "gym workout",
            ),
        ),
        (
            r"\b(flight|fly|flies|flying|plane|airplane|jet|sound|voice|hear|"
            r"hearing|vibration|vibrate|pressure|vacuum|silent|silence)\b",
            (
                "speaker closeup",
                "microphone studio",
                "guitar strings",
                "tuning fork",
                "sound mixer",
                "ocean waves",
                "jet plane flying",
            ),
        ),
        (
            r"\b(people|person|person|humans|crowd|crowds|crowded|population|"
            r"world|life|lives|living|born|birth|baby|child|children|family|love|"
            r"fear|happy|happiness|sad|stress|anxious|anxiety|calm|meditate|"
            r"meditation)\b",
            (
                "people walking",
                "city crowd",
                "baby laughing",
                "family walking",
                "person meditating",
                "friends laughing",
                "running person",
                "face closeup",
                "sunset silhouette",
            ),
        ),
        (
            r"\b(weight|weightless|weightlessness|mass|density|dense|force|forces|"
            r"friction|motion|speed|velocity|acceleration|momentum|inertia)\b",
            (
                "earth space",
                "planet rotation",
                "newton cradle",
                "pendulum swing",
                "water drops",
                "rocket launch",
                "galaxy animation",
                "laboratory glassware",
            ),
        ),
        (
            r"\b(magnet|magnets|magnetic|magnetism|compass|battery|batteries|wire|"
            r"wires|circuit|circuits|solar panel|solar panels|wind turbine|"
            r"wind turbines|power|generator|turbine|turbines)\b",
            (
                "magnet experiment",
                "circuit board",
                "solar panels",
                "wind turbines",
                "steam turbine",
                "battery terminals",
                "copper wire",
                "light bulb",
                "power lines",
            ),
        ),
        (
            r"\b(fungus|fungi|mushroom|mushrooms|spore|spores|mold|yeast|parasite|"
            r"parasites|infect|infection|infected)\b",
            (
                "mushroom forest",
                "ant colony",
                "green leaves",
                "microscope laboratory",
                "forest floor",
                "insect closeup",
            ),
        ),
        (
            r"\b(dead|death|die|dies|died|dying|kill|kills|killed|survive|survives|"
            r"survival|survived|alive)\b",
            (
                "forest waterfall",
                "seedling growing",
                "human body scan",
                "sunset silhouette",
                "moonlit forest",
                "ocean waves",
            ),
        ),
    )
)


def _normalize_keyword(raw_keyword: str) -> str:
    """Convert a model keyword into a clean 2-3 word Pixabay phrase."""
    cleaned = re.sub(r"['’]s\b", "", raw_keyword, flags=re.IGNORECASE)
    cleaned = re.sub(r"['’]", "", cleaned)
    cleaned = re.sub(r"[-_/–—]+", " ", cleaned)
    words = re.findall(r"[A-Za-z]+", cleaned)
    words = [word for word in words if word.casefold() not in _KEYWORD_STOPWORDS]
    if len(words) > 3:
        words = words[:3]
    return " ".join(words)


def _is_abstract_keyword(keyword: str) -> bool:
    """Return True for non-filmable, process-like, or malformed keywords."""
    normalized = " ".join(keyword.casefold().split())
    if normalized in _ABSTRACT_KEYWORD_PHRASES:
        return True
    tokens = normalized.split()
    if any(len(token) == 1 for token in tokens):
        return True
    return any(token in _ABSTRACT_KEYWORD_TOKENS for token in tokens)


def _keyword_repair_candidates(keyword: str) -> list[str]:
    """Concrete stock searches suggested by the words of a dropped keyword."""
    tokens = set(keyword.casefold().split())
    candidates: list[str] = []
    for triggers, items in _KEYWORD_REPAIR_HINTS:
        if tokens & triggers:
            for item in items:
                if item not in candidates:
                    candidates.append(item)
    return candidates


def _replacement_visuals(narration: str, topic: str) -> list[str]:
    """Ordered, concrete visual candidates for a scene that needs a new keyword."""
    hint, _ = _domain_hint(topic)
    domain_pool = _FALLBACK_VISUAL_POOLS.get(hint, ())
    domain_set = set(domain_pool) if hint else set()
    ordered: list[str] = []
    seen: set[str] = set()

    def add(items: tuple[str, ...]) -> None:
        for item in items:
            key = item.casefold()
            if key not in seen:
                seen.add(key)
                ordered.append(item)

    matched_hints = [
        visuals
        for pattern, visuals in _NARRATION_VISUAL_HINTS
        if pattern.search(narration)
    ]
    # Keep topic-domain matches first: an incidental word such as "light-years"
    # or "brightest" should not replace a space search with a clock or prism.
    primary_hints = [
        visuals
        for visuals in matched_hints
        if not domain_set or any(item in domain_set for item in visuals)
    ]
    if primary_hints:
        for position in range(max(len(visuals) for visuals in primary_hints)):
            for visuals in primary_hints:
                if position < len(visuals):
                    add((visuals[position],))
    if hint:
        add(domain_pool)
    # Round-robin across the remaining hints for cross-domain beats such as
    # "bones" or "blood" inside a space topic.
    secondary_hints = [visuals for visuals in matched_hints if visuals not in primary_hints]
    if secondary_hints:
        for position in range(max(len(visuals) for visuals in secondary_hints)):
            for visuals in secondary_hints:
                if position < len(visuals):
                    add((visuals[position],))
    add(_FALLBACK_VISUAL_POOLS.get("", ()))
    for name, pool in _FALLBACK_VISUAL_POOLS.items():
        if name not in (hint, ""):
            add(pool)
    return ordered


def _replacement_allowed(
    candidate: str, narration: str, used_keywords: set[str]
) -> bool:
    normalized = candidate.casefold()
    if normalized in used_keywords or normalized in _BANNED_FOOTAGE_KEYWORDS:
        return False
    if _is_abstract_keyword(normalized):
        return False
    if _normalize_keyword(candidate) != candidate:
        return False
    required_terms = _GENERIC_FOOTAGE_REQUIREMENTS.get(normalized)
    if required_terms and not any(
        term in narration.casefold() for term in required_terms
    ):
        return False
    return bool(re.fullmatch(r"[A-Za-z]+(?: [A-Za-z]+){1,2}", candidate))


def _fill_missing_keywords(
    keywords: list[str],
    preferred_lists: list[list[str]],
    narration: str,
    topic: str,
    used_keywords: set[str],
) -> None:
    """Fill keyword slots round-robin from targeted repairs, then safe pools."""
    max_len = max((len(items) for items in preferred_lists), default=0)
    for position in range(max_len):
        for items in preferred_lists:
            if len(keywords) >= 3:
                return
            if position >= len(items):
                continue
            candidate = items[position]
            if not _replacement_allowed(candidate, narration, used_keywords):
                continue
            keywords.append(candidate)
            used_keywords.add(candidate.casefold())
    for candidate in _replacement_visuals(narration, topic):
        if len(keywords) >= 3:
            return
        if not _replacement_allowed(candidate, narration, used_keywords):
            continue
        keywords.append(candidate)
        used_keywords.add(candidate.casefold())


def _strip_markdown_fences(content: str) -> str:
    text = content.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _scene_fields(raw_scene: dict[str, Any]) -> tuple[Any, Any]:
    """Read narration/keywords even when the model misspells a scene key."""
    narration = raw_scene.get("narration")
    if not isinstance(narration, str) or not narration.strip():
        for alias in (
            "narcription",
            "narific",
            "naration",
            "narraton",
            "narration_text",
            "narrative",
            "text",
        ):
            candidate = raw_scene.get(alias)
            if isinstance(candidate, str) and candidate.strip():
                narration = candidate
                break
    if not isinstance(narration, str) or not narration.strip():
        prose_candidates = [
            value
            for key, value in raw_scene.items()
            if key not in {"keywords", "keyword", "footage_keywords", "visuals", "visual_keywords"}
            and isinstance(value, str)
            and len(value.split()) >= 3
        ]
        if prose_candidates:
            narration = max(prose_candidates, key=lambda value: len(value.split()))
    raw_keywords = raw_scene.get("keywords")
    if raw_keywords is None:
        for alias in ("keyword", "footage_keywords", "visuals", "visual_keywords"):
            candidate = raw_scene.get(alias)
            if isinstance(candidate, list):
                raw_keywords = candidate
                break
    if raw_keywords is None:
        list_candidates = [
            value
            for value in raw_scene.values()
            if isinstance(value, list)
            and 2 <= len(value) <= 3
            and all(isinstance(item, str) for item in value)
        ]
        if list_candidates:
            raw_keywords = list_candidates[0]
    return narration, raw_keywords


def _validate_script(data: Any, clips: int, topic: str = "") -> GeneratedScript:
    if not isinstance(data, dict):
        raise ValueError("the top-level JSON value must be an object")

    title = data.get("title")
    description = data.get("description")
    if not isinstance(title, str) or not title.strip():
        raise ValueError("title must be a non-empty string")
    if not isinstance(description, str) or not description.strip():
        raise ValueError("description must be a non-empty string")

    alternatives = data.get("alternative_titles")
    if not isinstance(alternatives, list) or len(alternatives) != 3:
        raise ValueError("alternative_titles must contain exactly 3 items")
    if any(not isinstance(item, str) or not item.strip() for item in alternatives):
        raise ValueError("every alternative title must be a non-empty string")

    raw_hashtags = data.get("hashtags")
    if not isinstance(raw_hashtags, list) or len(raw_hashtags) != 5:
        raise ValueError("hashtags must contain exactly 5 items")
    if any(not isinstance(tag, str) or not tag.strip() for tag in raw_hashtags):
        raise ValueError("every hashtag must be a non-empty string")
    hashtags = []
    for raw_tag in raw_hashtags:
        tag = raw_tag.strip()
        tag = tag if tag.startswith("#") else f"#{tag}"
        if re.search(r"\s", tag):
            raise ValueError("hashtags cannot contain spaces")
        hashtags.append(tag)

    def is_curiosity_question(text: str) -> bool:
        return bool(
            re.match(r"^(what|why|how|which|who|where|when)\b", text, re.IGNORECASE)
            and text.endswith("?")
        )

    raw_hooks = data.get("hooks")
    if not isinstance(raw_hooks, list) or len(raw_hooks) != 5:
        raise ValueError("hooks must contain exactly 5 items")
    hooks: list[Hook] = []
    for index, raw_hook in enumerate(raw_hooks, start=1):
        if not isinstance(raw_hook, dict):
            raise ValueError(f"hook {index} must be an object")
        text = raw_hook.get("text")
        score = raw_hook.get("score")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"hook {index} text must be a non-empty string")
        text = " ".join(text.split())
        if len(text.split()) > 10:
            raise ValueError(f"hook {index} exceeds 10 words")
        if re.match(r"^(hi|hello|hey)\b", text, flags=re.IGNORECASE):
            raise ValueError(f"hook {index} cannot be a greeting")
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise ValueError(f"hook {index} score must be a number")
        if not math.isfinite(float(score)) or not 0 <= float(score) <= 100:
            raise ValueError(f"hook {index} score must be between 0 and 100")
        hooks.append(Hook(text, float(score)))
    if len({hook.text.casefold() for hook in hooks}) != 5:
        raise ValueError("all candidate hooks must be distinct")

    question_hooks = [hook for hook in hooks if is_curiosity_question(hook.text)]
    if not question_hooks:
        raise ValueError(
            "at least one hook must be an open curiosity question starting with "
            "What/Why/How/Which/Who/Where/When and ending with '?'"
        )
    hooks.sort(key=lambda hook: hook.score, reverse=True)
    # Variants may use punchy statements, but the default opening hook must be a
    # curiosity question. Promote the highest-scoring question instead of failing
    # a whole script when a statement happens to score slightly higher.
    primary_hook = max(question_hooks, key=lambda hook: hook.score)
    if hooks[0].text.casefold() != primary_hook.text.casefold():
        hooks = [
            primary_hook,
            *(hook for hook in hooks if hook.text.casefold() != primary_hook.text.casefold()),
        ]

    raw_scenes = data.get("scenes")
    if not isinstance(raw_scenes, list) or len(raw_scenes) != clips:
        raise ValueError(f"scenes must contain exactly {clips} items")
    scenes: list[Scene] = []
    used_keywords: set[str] = set()
    for index, raw_scene in enumerate(raw_scenes, start=1):
        if not isinstance(raw_scene, dict):
            raise ValueError(f"scene {index} must be an object")
        narration, raw_keywords = _scene_fields(raw_scene)
        if not isinstance(narration, str) or not narration.strip():
            raise ValueError(f"scene {index} narration must be a non-empty string")
        if not isinstance(raw_keywords, list) or not 2 <= len(raw_keywords) <= 3:
            raise ValueError(f"scene {index} needs 2-3 footage keywords")
        narration_text = " ".join(narration.split())
        keywords: list[str] = []
        preferred_lists: list[list[str]] = []
        for raw_keyword in raw_keywords:
            if not isinstance(raw_keyword, str):
                raise ValueError(f"scene {index} keywords must be strings")
            keyword = _normalize_keyword(raw_keyword)
            if not re.fullmatch(r"[A-Za-z]+(?: [A-Za-z]+){1,2}", keyword):
                raise ValueError(f"scene {index} keywords must contain 2-3 English words")
            normalized = keyword.casefold()
            required_terms = _GENERIC_FOOTAGE_REQUIREMENTS.get(normalized)
            if required_terms and not any(
                term in narration.casefold() for term in required_terms
            ):
                # Generic filler: drop and refill from targeted/context pools
                # instead of paying for a slow full repair round-trip.
                preferred_lists.append(_keyword_repair_candidates(keyword))
                continue
            if normalized in _BANNED_FOOTAGE_KEYWORDS or _is_abstract_keyword(keyword):
                # Abstract filler: same deterministic drop-and-refill path.
                preferred_lists.append(_keyword_repair_candidates(keyword))
                continue
            if normalized in used_keywords:
                # Repeated visuals are the most common model slip, and retrying a
                # whole 30k-character prompt for them is slow and unreliable.
                # Drop the repeat and refill from targeted/context pools.
                preferred_lists.append(_keyword_repair_candidates(keyword))
                continue
            used_keywords.add(normalized)
            keywords.append(keyword)
        if len(keywords) < 3:
            _fill_missing_keywords(
                keywords,
                preferred_lists,
                narration_text,
                topic,
                used_keywords,
            )
        if not 2 <= len(keywords) <= 3:
            raise ValueError(
                f"scene {index} needs 2-3 unique, concrete footage keywords"
            )
        scenes.append(Scene(narration_text, keywords))

    total_words = sum(len(scene.narration.split()) for scene in scenes)
    if not MIN_NARRATION_WORDS <= total_words <= MAX_NARRATION_WORDS:
        raise ValueError(
            f"total narration must be {MIN_NARRATION_WORDS}-{MAX_NARRATION_WORDS} "
            f"words, got {total_words}"
        )

    best_hook = hooks[0].text
    if not scenes[0].narration.casefold().startswith(best_hook.casefold()):
        raise ValueError("scene 1 narration must open with the highest-scoring hook")

    return GeneratedScript(
        title.strip(),
        [item.strip() for item in alternatives],
        description.strip(),
        hashtags,
        hooks,
        scenes,
    )


def _error_guidance(exc: Exception, clips: int) -> str:
    message = str(exc)
    scene_low = max(12, TARGET_NARRATION_LOW // clips)
    scene_high = max(scene_low + 1, round(TARGET_NARRATION_HIGH / clips))
    word_match = re.search(r"got (\d+)", message)
    if "narration must be" in message and word_match:
        got = int(word_match.group(1))
        if got < TARGET_NARRATION_LOW:
            return (
                f"The previous narration had {got} words; add about "
                f"{max(1, TARGET_NARRATION_WORDS - got)} spoken words of concrete sourced "
                f"detail so the total lands at 104-116 (about {scene_low}-{scene_high} words per scene)."
            )
        if got > TARGET_NARRATION_HIGH:
            return (
                f"The previous narration had {got} words; cut about "
                f"{max(1, got - TARGET_NARRATION_WORDS)} words of filler or secondary detail. "
                f"Keep every scene to {scene_low}-{scene_high} words and the total at 104-116."
            )
        return f"Adjust the narration to 104-116 words total (it had {got})."
    if "abstract filler" in message:
        return (
            "Replace only that keyword with a concrete, filmable 2-3 word visual that appears in "
            "the scene's narration (for example: galaxy animation, earth space, sun surface, "
            "supernova explosion, telescope observatory, human body scan, lightning storm, "
            "volcano eruption). Keep every other field unchanged."
        )
    if "generic space filler" in message:
        return (
            "Replace only that keyword with a literal visual named or implied by the scene's "
            "narration, not generic nebula/starfield filler. Keep every other field unchanged."
        )
    if "keyword" in message.lower():
        return (
            "Fix the footage keywords so every scene has 2-3 distinct, concrete 2-3 word visual "
            "phrases and no keyword repeats anywhere. Keep the narration, hooks, and titles unchanged."
        )
    if "scene 1 narration must open" in message:
        return (
            "Make scene 1 narration begin with the exact text of hooks[0], then continue the "
            "existing first scene naturally. Keep every other field unchanged."
        )
    if "hook" in message.lower():
        return (
            "Fix the hooks so hooks[0] is an open What/Why/How/Which/Who/Where/When question "
            "ending in '?', hooks[0] matches the exact opening words of scene 1, all 5 hooks are "
            "distinct and at most 10 words, and no hook is a greeting. Keep the rest of the script unchanged."
        )
    return ""


def _retry_instruction(exc: Exception, clips: int) -> str:
    guidance = _error_guidance(exc, clips)
    guidance_text = f" {guidance}" if guidance else ""
    return (
        f"That response was invalid: {exc}.{guidance_text} "
        f"Return the complete corrected raw JSON only (all fields), using only the supplied "
        f"research and exactly {clips} scenes."
    )


def _repair_prompt(
    topic: str,
    clips: int,
    content: str,
    exc: Exception,
    research: Research | None = None,
) -> list[dict[str, str]]:
    """Compact correction pass: no full prompt, preserving the existing facts."""
    scene_low = max(12, TARGET_NARRATION_LOW // clips)
    scene_high = max(scene_low + 1, round(TARGET_NARRATION_HIGH / clips))
    sentence_low = max(5, round(scene_low / 3))
    sentence_high = max(sentence_low + 1, round(scene_high / 3))
    guidance = _error_guidance(exc, clips)
    guidance_text = f"\n{guidance}" if guidance else ""
    original = content.strip()
    if len(original) > 16000:
        original = original[:16000]
    word_summary = ""
    try:
        parsed = json.loads(_strip_markdown_fences(original))
        raw_scenes = parsed.get("scenes") if isinstance(parsed, dict) else None
        if isinstance(raw_scenes, list):
            counts = []
            for scene in raw_scenes:
                if isinstance(scene, dict):
                    narration, _ = _scene_fields(scene)
                    counts.append(
                        len(narration.split()) if isinstance(narration, str) else 0
                    )
                else:
                    counts.append(0)
            word_summary = (
                f"\nCURRENT WORD COUNTS: total {sum(counts)}; scenes {counts}. "
                f"Target total 104-116 (hard limit 100-130); each scene {scene_low}-{scene_high}."
            )
    except (json.JSONDecodeError, TypeError, ValueError):
        pass
    research_excerpt = ""
    if research is not None and research.sources:
        excerpt = _prompt_research_text(research, max_sources=2, max_chars=1800)
        if excerpt:
            research_excerpt = (
                "\n\nSOURCE EXCERPTS (use only facts explicitly stated here; do not invent "
                f"outside facts):\n{excerpt}"
            )
    return [
        {
            "role": "system",
            "content": (
                "You repair invalid YouTube Shorts script JSON. Preserve the existing facts "
                "and story. Work efficiently and keep reasoning brief. Return only one valid "
                "JSON object in your final content, with no markdown fences or commentary."
            ),
        },
        {
            "role": "user",
            "content": f"""Repair this {clips}-scene science Shorts script about: {topic}

VALIDATION ERROR: {exc}{guidance_text}{word_summary}

REPAIR RULES:
- Return the COMPLETE corrected JSON object with the exact same shape: title, alternative_titles (3), description, hashtags (5), hooks (5 objects with text and score), scenes ({clips} objects with narration and keywords).
- Keep every accurate fact, number, name, and the existing story. Do not invent new facts or outside information; only cut filler, tighten wording, or replace invalid keywords.
- Hooks: 5 distinct hooks, each at most 10 words, no greeting. hooks[0] must be an open What/Why/How/Which/Who/Where/When question ending in "?". Scene 1 narration must start with the exact text of hooks[0].
- Narration total MUST be 100-130 words, ideally 104-116. Keep each scene to {scene_low}-{scene_high} words (scene 1's count includes the hook). Every scene should contain 3 sentences of about {sentence_low}-{sentence_high} words each. If the total is too low, expand existing facts in the script with concrete sourced details and add a third sentence to short scenes; do not shorten scenes that are already within budget. If the total is too high, trim filler without dropping below {scene_low} words in any scene. Count every word before answering.
- Keywords: each scene needs 2-3 unique, concrete, filmable 2-3 word phrases that match that scene's narration. No keyword may repeat within a scene or across scenes. No abstract terms or generic nebula/starfield filler.
- Return raw JSON only, with no markdown fences.{research_excerpt}

INVALID JSON TO REPAIR:
{original}""",
        },
    ]


def _parse_script(content: str, clips: int, topic: str = "") -> GeneratedScript:
    cleaned = _strip_markdown_fences(content)
    try:
        data: Any = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        if start < 0:
            raise
        try:
            # Ignore harmless trailing characters some models add after the object.
            data, _ = json.JSONDecoder().raw_decode(cleaned[start:])
        except json.JSONDecodeError:
            end = cleaned.rfind("}")
            if end <= start:
                raise
            data = json.loads(cleaned[start : end + 1])
    return _validate_script(data, clips, topic)


def script_from_dict(data: Any, clips: int, topic: str = "") -> GeneratedScript:
    return _validate_script(data, clips, topic)


def variant_scenes(script: GeneratedScript, variant_index: int) -> tuple[Hook, list[Scene]]:
    selected = script.hooks[variant_index]
    best = script.hooks[0]
    first = script.scenes[0]
    suffix = first.narration[len(best.text) :]
    narration = first.narration if variant_index == 0 else selected.text + suffix
    scenes = [replace(first, narration=narration), *script.scenes[1:]]
    return selected, scenes


def _is_authorization_failure(exc: Exception) -> bool:
    if getattr(exc, "status_code", None) != 403:
        return False
    body = getattr(exc, "body", None)
    if isinstance(body, dict) and "authorization failed" in str(body.get("detail", "")).lower():
        return True
    response = getattr(exc, "response", None)
    try:
        payload = response.json() if response is not None else {}
    except (ValueError, AttributeError):
        payload = {}
    return isinstance(payload, dict) and "authorization failed" in str(
        payload.get("detail", "")
    ).lower()


def _stream_completion(
    model_client: Any, request: dict[str, Any]
) -> tuple[str, str | None]:
    """Read a streamed chat completion, accumulating only final content chunks."""
    stream = model_client.chat.completions.create(**request)
    parts: list[str] = []
    finish_reason: str | None = None
    try:
        for chunk in stream:
            choices = getattr(chunk, "choices", None) or []
            if not choices:
                continue
            choice = choices[0]
            delta = getattr(choice, "delta", None)
            if isinstance(delta, dict):
                text = delta.get("content")
            else:
                text = getattr(delta, "content", None)
            if isinstance(text, list):
                text = "".join(
                    part
                    if isinstance(part, str)
                    else str(
                        part.get("text", "")
                        if isinstance(part, dict)
                        else getattr(part, "text", "") or ""
                    )
                    for part in text
                )
            if isinstance(text, str) and text:
                parts.append(text)
            reason = getattr(choice, "finish_reason", None)
            if reason:
                finish_reason = str(reason)
    finally:
        close = getattr(stream, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass
    return "".join(parts), finish_reason


def generate_script(
    topic: str, clips: int, api_key: str, research: Research, cache_path: Path
) -> GeneratedScript:
    cached = read_json(cache_path)
    if (
        isinstance(cached, dict)
        and cached.get("version") == SCRIPT_PROMPT_VERSION
        and str(cached.get("topic", "")).casefold() == topic.casefold()
        and cached.get("clips") == clips
    ):
        try:
            script = script_from_dict(cached.get("script"), clips, topic)
            print("      Using cached NVIDIA script.", flush=True)
            return script
        except (TypeError, ValueError):
            pass

    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError(
            "The openai package is missing. Run: python -m pip install -r requirements.txt"
        ) from exc

    client = OpenAI(
        api_key=api_key.strip(),
        base_url=NVIDIA_BASE_URL,
        timeout=DEFAULT_MODEL_TIMEOUT,
        max_retries=0,
    )
    configured_model = os.environ.get("NVIDIA_MODEL", "").strip() or DEFAULT_NVIDIA_MODEL
    models = list(dict.fromkeys((configured_model, *NVIDIA_MODEL_FALLBACKS)))
    prompt = _script_prompt(topic, clips, research)
    errors: list[str] = []

    for model_index, model in enumerate(models):
        print(f"      Using NVIDIA model: {model}", flush=True)
        timeout = NVIDIA_MODEL_TIMEOUTS.get(model, DEFAULT_MODEL_TIMEOUT)
        model_client = (
            client.with_options(timeout=timeout) if hasattr(client, "with_options") else client
        )
        has_next_model = model_index < len(models) - 1
        max_attempts = 4
        messages = list(prompt)

        for attempt in range(max_attempts):
            request: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "temperature": 0.35 if attempt == 0 else 0.2,
                "max_tokens": 6144 if attempt == 0 else 4096,
            }
            if model in JSON_OBJECT_MODELS:
                request["response_format"] = {"type": "json_object"}
                # Streaming keeps the connection alive during slow generations and
                # lets the read timeout apply between chunks instead of to the whole call.
                request["stream"] = True
            if model.casefold().startswith(QWEN_MODEL_PREFIXES):
                # Skip hidden reasoning tokens: much faster and avoids gateway timeouts.
                request["extra_body"] = {
                    "chat_template_kwargs": {"enable_thinking": False}
                }
            try:
                if model in JSON_OBJECT_MODELS:
                    content, finish_reason = _stream_completion(model_client, request)
                else:
                    completion = model_client.chat.completions.create(**request)
                    choice = completion.choices[0]
                    # Only final content is parsed; reasoning_content is deliberately ignored.
                    content = choice.message.content or ""
                    finish_reason = choice.finish_reason
            except Exception as exc:
                status_code = getattr(exc, "status_code", None)
                if status_code == 401 or _is_authorization_failure(exc):
                    raise RuntimeError(
                        "NVIDIA authorization failed. Generate a new NVIDIA_API_KEY "
                        "from NVIDIA Build with inference access, then set it in this terminal."
                    ) from exc
                if status_code in (403, 404, 410):
                    reason = f"returned HTTP {status_code}"
                elif status_code is not None:
                    reason = f"failed with HTTP {status_code}"
                else:
                    reason = f"request failed ({type(exc).__name__})"
                errors.append(f"{model}: {reason}")
                if has_next_model:
                    print(f"      {model} {reason}; trying the next model...", flush=True)
                    break
                raise RuntimeError(
                    f"NVIDIA API request failed for {model}: {reason}. "
                    "Check the API key and configured model access."
                ) from exc

            if not content.strip():
                reason = (
                    "returned no final JSON (reasoning used the token budget)"
                    if finish_reason == "length"
                    else f"returned empty content (finish reason: {finish_reason})"
                )
                errors.append(f"{model}: {reason}")
                if has_next_model:
                    print(f"      {model} {reason}; trying the next model...", flush=True)
                    break
                raise RuntimeError(f"{model} {reason}.")

            try:
                script = _parse_script(content, clips, topic)
            except (json.JSONDecodeError, ValueError) as exc:
                errors.append(f"{model}: invalid script JSON ({exc})")
                if attempt + 1 < max_attempts:
                    if attempt == 0:
                        print(
                            f"      Invalid script ({exc}); repairing with a compact "
                            f"prompt ({attempt + 2}/{max_attempts})...",
                            flush=True,
                        )
                    else:
                        print(
                            f"      Still invalid ({exc}); repairing again "
                            f"({attempt + 2}/{max_attempts})...",
                            flush=True,
                        )
                    messages = _repair_prompt(topic, clips, content, exc, research)
                    continue
                if has_next_model:
                    print(
                        f"      {model} returned an invalid script after retries ({exc}); "
                        "trying the next model...",
                        flush=True,
                    )
                    break
                raise RuntimeError(
                    f"NVIDIA returned invalid script JSON after retries: {exc}"
                ) from exc

            write_json(
                cache_path,
                {
                    "version": SCRIPT_PROMPT_VERSION,
                    "topic": topic,
                    "clips": clips,
                    "script": script_to_dict(script),
                },
            )
            return script

    raise RuntimeError(
        "NVIDIA script generation failed for every model: " + "; ".join(errors)
    )


def _trim_voice_silence(source: Path, destination: Path) -> None:
    from media import run_ffmpeg

    silence_filter = (
        "silenceremove=start_periods=1:start_threshold=-50dB:start_silence=0.05,"
        "silenceremove=stop_periods=-1:stop_duration=0.65:stop_threshold=-50dB:"
        "stop_silence=0.18,areverse,"
        "silenceremove=start_periods=1:start_threshold=-50dB:start_silence=0.05,areverse"
    )
    run_ffmpeg(
        [
            "-i",
            str(source),
            "-af",
            silence_filter,
            "-c:a",
            "libmp3lame",
            "-q:a",
            "2",
            str(destination),
        ]
    )


def generate_voiceovers(scenes: list[Scene], voice: str, work_dir: Path) -> list[Path]:
    try:
        import edge_tts
    except ImportError as exc:
        raise RuntimeError(
            "The edge-tts package is missing. Run: python -m pip install -r requirements.txt"
        ) from exc

    paths = [work_dir / f"voice_{index:02d}.mp3" for index in range(1, len(scenes) + 1)]

    async def create_all() -> None:
        for index, (scene, path) in enumerate(zip(scenes, paths), start=1):
            raw_path = work_dir / f"voice_{index:02d}_raw.mp3"
            manifest_path = work_dir / f"voice_{index:02d}.json"
            manifest = read_json(manifest_path, {})
            cache_valid = (
                manifest.get("narration") == scene.narration
                and manifest.get("voice") == voice
                and stamp_matches(path, manifest.get("output"))
            )
            if cache_valid:
                print(f"      Voiceover {index}/{len(scenes)} (cached).", flush=True)
                continue

            print(f"      Voiceover {index}/{len(scenes)}...", flush=True)
            try:
                await edge_tts.Communicate(scene.narration, voice).save(str(raw_path))
            except Exception as exc:
                raw_path.unlink(missing_ok=True)
                raise RuntimeError(
                    f"edge-tts failed for scene {index}. Check the voice and connection: {exc}"
                ) from exc
            if not raw_path.exists() or raw_path.stat().st_size == 0:
                raise RuntimeError(f"edge-tts created an empty file for scene {index}")
            _trim_voice_silence(raw_path, path)
            raw_path.unlink(missing_ok=True)
            write_json(
                manifest_path,
                {
                    "narration": scene.narration,
                    "voice": voice,
                    "output": file_stamp(path),
                },
            )

    asyncio.run(create_all())
    return paths
