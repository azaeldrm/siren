// SPDX-License-Identifier: MIT

#![cfg(feature = "kokoro")]

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use siren_core::normalize::{NormalizeOptions, normalize_english};
use siren_core::phonemes::{EnglishAccent, EnglishPhonemizer};
use siren_families::kokoro::family::fix_kokoro_phonemes;

struct HeteronymCase {
    word: &'static str,
    category: &'static str,
    sent_a: &'static str,
    /// Substring expected in the phonemized word for context A (US IPA).
    marker_a: &'static str,
    sent_b: &'static str,
    /// Substring expected in the phonemized word for context B (US IPA).
    marker_b: &'static str,
}

const HETERONYMS: &[HeteronymCase] = &[
    // --- Vowel / consonant shifts (30) ---
    HeteronymCase {
        word: "read",
        category: "vowel_consonant",
        sent_a: "I read books every day.",
        marker_a: "ˈi",
        sent_b: "I read that book yesterday.",
        marker_b: "ˈɛ",
    },
    HeteronymCase {
        word: "lead",
        category: "vowel_consonant",
        sent_a: "Please lead the way.",
        marker_a: "ˈi",
        sent_b: "The pipe is made of lead.",
        marker_b: "ˈɛ",
    },
    HeteronymCase {
        word: "live",
        category: "vowel_consonant",
        sent_a: "They live in Boston.",
        marker_a: "ˈɪv",
        sent_b: "It is a live broadcast.",
        marker_b: "ˈIv",
    },
    HeteronymCase {
        word: "wind",
        category: "vowel_consonant",
        sent_a: "The wind is blowing.",
        marker_a: "ˈɪnd",
        sent_b: "Please wind the clock.",
        marker_b: "ˈInd",
    },
    HeteronymCase {
        word: "bow",
        category: "vowel_consonant",
        sent_a: "Take a deep bow.",
        marker_a: "ˈW",
        sent_b: "Tie a neat bow.",
        marker_b: "ˈO",
    },
    HeteronymCase {
        word: "tear",
        category: "vowel_consonant",
        sent_a: "A single tear fell.",
        marker_a: "ˈɪ",
        sent_b: "Do not tear the page.",
        marker_b: "ˈɛ",
    },
    HeteronymCase {
        word: "bass",
        category: "vowel_consonant",
        sent_a: "He caught a large bass.",
        marker_a: "ˈæ",
        sent_b: "She plays the bass guitar.",
        marker_b: "ˈA",
    },
    HeteronymCase {
        word: "close",
        category: "vowel_consonant",
        sent_a: "Stand close to me.",
        marker_a: "s",
        sent_b: "Please close the door.",
        marker_b: "z",
    },
    HeteronymCase {
        word: "use",
        category: "vowel_consonant",
        sent_a: "What is the use of it?",
        marker_a: "s",
        sent_b: "I use a hammer.",
        marker_b: "z",
    },
    HeteronymCase {
        word: "abuse",
        category: "vowel_consonant",
        sent_a: "Report any abuse now.",
        marker_a: "s",
        sent_b: "Do not abuse the system.",
        marker_b: "z",
    },
    HeteronymCase {
        word: "excuse",
        category: "vowel_consonant",
        sent_a: "That is a weak excuse.",
        marker_a: "ˈus",
        sent_b: "Please excuse the delay.",
        marker_b: "ˈuz",
    },
    HeteronymCase {
        word: "house",
        category: "vowel_consonant",
        sent_a: "They bought a new house.",
        marker_a: "s",
        sent_b: "This barn can house sheep.",
        marker_b: "z",
    },
    HeteronymCase {
        word: "mouth",
        category: "vowel_consonant",
        sent_a: "Open your mouth wide.",
        marker_a: "θ",
        sent_b: "Do not mouth the words.",
        marker_b: "ð",
    },
    HeteronymCase {
        word: "row",
        category: "vowel_consonant",
        sent_a: "Sit in the front row.",
        marker_a: "ˈO",
        sent_b: "They had a loud row.",
        marker_b: "ˈW",
    },
    HeteronymCase {
        word: "sow",
        category: "vowel_consonant",
        sent_a: "Farmers sow the seeds.",
        marker_a: "ˈO",
        sent_b: "A large sow rested.",
        marker_b: "ˈW",
    },
    HeteronymCase {
        word: "wound",
        category: "vowel_consonant",
        sent_a: "Clean the deep wound.",
        marker_a: "ˈu",
        sent_b: "She wound the yarn.",
        marker_b: "ˈW",
    },
    HeteronymCase {
        word: "dove",
        category: "vowel_consonant",
        sent_a: "A white dove flew by.",
        marker_a: "ˈʌ",
        sent_b: "He dove into the pool.",
        marker_b: "ˈO",
    },
    HeteronymCase {
        word: "polish",
        category: "vowel_consonant",
        sent_a: "Apply wax polish today.",
        marker_a: "ˈɑ",
        sent_b: "My friend is Polish.",
        marker_b: "ˈO",
    },
    HeteronymCase {
        word: "minute",
        category: "vowel_consonant",
        sent_a: "Wait one more minute.",
        marker_a: "ˈɪ",
        sent_b: "It was a minute detail.",
        marker_b: "jˈu",
    },
    HeteronymCase {
        word: "sewer",
        category: "vowel_consonant",
        sent_a: "The storm filled the sewer.",
        marker_a: "ˈu",
        sent_b: "A skilled sewer mended it.",
        marker_b: "ˈO",
    },
    HeteronymCase {
        word: "slough",
        category: "vowel_consonant",
        sent_a: "Frogs live in the slough.",
        marker_a: "ˈu",
        sent_b: "Snakes slough old skin.",
        marker_b: "ˈʌf",
    },
    HeteronymCase {
        word: "moped",
        category: "vowel_consonant",
        sent_a: "He rode a blue moped.",
        marker_a: "ˈO",
        sent_b: "He moped around all day.",
        marker_b: "pt",
    },
    HeteronymCase {
        word: "number",
        category: "vowel_consonant",
        sent_a: "Dial the phone number.",
        marker_a: "mb",
        sent_b: "My thumb feels number.",
        marker_b: "ˈʌmə",
    },
    HeteronymCase {
        word: "primer",
        category: "vowel_consonant",
        sent_a: "Read the basic primer.",
        marker_a: "ˈɪ",
        sent_b: "Paint a coat of primer.",
        marker_b: "ˈI",
    },
    HeteronymCase {
        word: "putting",
        category: "vowel_consonant",
        sent_a: "She is putting it away.",
        marker_a: "ˈʊ",
        sent_b: "He practiced putting greens.",
        marker_b: "ˈʌ",
    },
    HeteronymCase {
        word: "diffuse",
        category: "vowel_consonant",
        sent_a: "The light was diffuse.",
        marker_a: "s",
        sent_b: "Fans diffuse the smoke.",
        marker_b: "z",
    },
    HeteronymCase {
        word: "gill",
        category: "vowel_consonant",
        sent_a: "Fish breathe with a gill.",
        marker_a: "ɡ",
        sent_b: "Measure one gill of milk.",
        marker_b: "ʤ",
    },
    HeteronymCase {
        word: "does",
        category: "vowel_consonant",
        sent_a: "She does her work well.",
        marker_a: "ˈʌ",
        sent_b: "Two does crossed the road.",
        marker_b: "ˈO",
    },
    HeteronymCase {
        word: "learned",
        category: "vowel_consonant",
        sent_a: "He learned to swim fast.",
        marker_a: "nd",
        sent_b: "A learned scholar spoke.",
        marker_b: "nɪd",
    },
    HeteronymCase {
        word: "aged",
        category: "vowel_consonant",
        sent_a: "The cheese aged for years.",
        marker_a: "ʤd",
        sent_b: "We helped the aged man.",
        marker_b: "ʤɪd",
    },
    // --- Additional vowel / inflectional shifts (10) ---
    HeteronymCase {
        word: "blessed",
        category: "vowel_consonant",
        sent_a: "The priest blessed them.",
        marker_a: "st",
        sent_b: "They are blessed people.",
        marker_b: "sɪd",
    },
    HeteronymCase {
        word: "dogged",
        category: "vowel_consonant",
        sent_a: "Bad luck dogged his steps.",
        marker_a: "ɡd",
        sent_b: "Her dogged effort won.",
        marker_b: "ɡɪd",
    },
    HeteronymCase {
        word: "ragged",
        category: "vowel_consonant",
        sent_a: "They ragged on him daily.",
        marker_a: "ɡd",
        sent_b: "He wore a ragged coat.",
        marker_b: "ɡɪd",
    },
    HeteronymCase {
        word: "wicked",
        category: "vowel_consonant",
        sent_a: "Sweat wicked off his shirt.",
        marker_a: "kt",
        sent_b: "A wicked witch appeared.",
        marker_b: "kɪd",
    },
    HeteronymCase {
        word: "axes",
        category: "vowel_consonant",
        sent_a: "Chop wood with sharp axes.",
        marker_a: "ˈæ",
        sent_b: "Draw the two graph axes.",
        marker_b: "ˈi",
    },
    HeteronymCase {
        word: "advise",
        category: "vowel_consonant",
        sent_a: "Experts advise caution.",
        marker_a: "z",
        sent_b: "Take my good advise.",
        marker_b: "s",
    },
    HeteronymCase {
        word: "resume",
        category: "vowel_consonant",
        sent_a: "We will resume at noon.",
        marker_a: "ˈu",
        sent_b: "Submit your resume today.",
        marker_b: "A",
    },
    HeteronymCase {
        word: "routed",
        category: "vowel_consonant",
        sent_a: "Our team routed the rivals.",
        marker_a: "ˈW",
        sent_b: "Calls routed through Paris.",
        marker_b: "ˈu",
    },
    HeteronymCase {
        word: "tarry",
        category: "vowel_consonant",
        sent_a: "Do not tarry on the road.",
        marker_a: "ˈɛ",
        sent_b: "The deck was very tarry.",
        marker_b: "ˈɑ",
    },
    HeteronymCase {
        word: "entrance",
        category: "vowel_consonant",
        sent_a: "Use the side entrance.",
        marker_a: "ˈɛn",
        sent_b: "The music will entrance us.",
        marker_b: "ˈæn",
    },
    // --- Noun vs verb stress shift (55) ---
    HeteronymCase {
        word: "record",
        category: "stress_shift",
        sent_a: "She broke a world record.",
        marker_a: "ˈɛ",
        sent_b: "Please record the show.",
        marker_b: "ˈɔ",
    },
    HeteronymCase {
        word: "present",
        category: "stress_shift",
        sent_a: "He wrapped a nice present.",
        marker_a: "pɹˈɛ",
        sent_b: "They present the award.",
        marker_b: "zˈɛ",
    },
    HeteronymCase {
        word: "project",
        category: "stress_shift",
        sent_a: "The team finished the project.",
        marker_a: "pɹˈɑ",
        sent_b: "Please project your voice.",
        marker_b: "ʤˈɛ",
    },
    HeteronymCase {
        word: "produce",
        category: "stress_shift",
        sent_a: "Buy fresh produce today.",
        marker_a: "pɹˈO",
        sent_b: "Factories produce cars.",
        marker_b: "dˈu",
    },
    HeteronymCase {
        word: "object",
        category: "stress_shift",
        sent_a: "Pick up the heavy object.",
        marker_a: "ˈɑb",
        sent_b: "I strongly object to that.",
        marker_b: "ˈɛkt",
    },
    HeteronymCase {
        word: "subject",
        category: "stress_shift",
        sent_a: "Pick a history subject.",
        marker_a: "sˈʌb",
        sent_b: "Do not subject us to noise.",
        marker_b: "ˈɛkt",
    },
    HeteronymCase {
        word: "desert",
        category: "stress_shift",
        sent_a: "Camels cross the desert.",
        marker_a: "dˈɛ",
        sent_b: "Do not desert your post.",
        marker_b: "zˈɜ",
    },
    HeteronymCase {
        word: "refuse",
        category: "stress_shift",
        sent_a: "Bag the garden refuse.",
        marker_a: "ɹˈɛ",
        sent_b: "I refuse that offer.",
        marker_b: "fjˈu",
    },
    HeteronymCase {
        word: "content",
        category: "stress_shift",
        sent_a: "Check the box content.",
        marker_a: "kˈɑn",
        sent_b: "She feels very content.",
        marker_b: "tˈɛ",
    },
    HeteronymCase {
        word: "contract",
        category: "stress_shift",
        sent_a: "Sign the new contract.",
        marker_a: "kˈɑn",
        sent_b: "Metals contract when cold.",
        marker_b: "ˈækt",
    },
    HeteronymCase {
        word: "conduct",
        category: "stress_shift",
        sent_a: "Good conduct is required.",
        marker_a: "kˈɑn",
        sent_b: "She will conduct the choir.",
        marker_b: "dˈʌ",
    },
    HeteronymCase {
        word: "conflict",
        category: "stress_shift",
        sent_a: "They resolved the conflict.",
        marker_a: "kˈɑn",
        sent_b: "Two rules conflict here.",
        marker_b: "lˈɪ",
    },
    HeteronymCase {
        word: "contest",
        category: "stress_shift",
        sent_a: "She won the contest.",
        marker_a: "kˈɑn",
        sent_b: "They contest the result.",
        marker_b: "tˈɛ",
    },
    HeteronymCase {
        word: "contrast",
        category: "stress_shift",
        sent_a: "Strong contrast helps.",
        marker_a: "kˈɑn",
        sent_b: "We contrast two methods.",
        marker_b: "ˈæst",
    },
    HeteronymCase {
        word: "convert",
        category: "stress_shift",
        sent_a: "He is a new convert.",
        marker_a: "kˈɑn",
        sent_b: "Please convert this file.",
        marker_b: "vˈɜ",
    },
    HeteronymCase {
        word: "convict",
        category: "stress_shift",
        sent_a: "The convict escaped jail.",
        marker_a: "kˈɑn",
        sent_b: "The jury will convict him.",
        marker_b: "vˈɪ",
    },
    HeteronymCase {
        word: "default",
        category: "stress_shift",
        sent_a: "Use the safe default.",
        marker_a: "dˈi",
        sent_b: "They may default on loans.",
        marker_b: "fˈɔ",
    },
    HeteronymCase {
        word: "defect",
        category: "stress_shift",
        sent_a: "Found a minor defect.",
        marker_a: "dˈi",
        sent_b: "A spy tried to defect.",
        marker_b: "fˈɛ",
    },
    HeteronymCase {
        word: "digest",
        category: "stress_shift",
        sent_a: "Read the weekly digest.",
        marker_a: "dˈI",
        sent_b: "Let the food digest.",
        marker_b: "ʤˈɛ",
    },
    HeteronymCase {
        word: "discount",
        category: "stress_shift",
        sent_a: "Get a ten percent discount.",
        marker_a: "dˈɪs",
        sent_b: "Do not discount her work.",
        marker_b: "ˈW",
    },
    HeteronymCase {
        word: "escort",
        category: "stress_shift",
        sent_a: "He hired an armed escort.",
        marker_a: "ˈɛs",
        sent_b: "We will escort you home.",
        marker_b: "ˈɔ",
    },
    HeteronymCase {
        word: "exploit",
        category: "stress_shift",
        sent_a: "A bold exploit succeeded.",
        marker_a: "ˈɛk",
        sent_b: "Do not exploit workers.",
        marker_b: "ˈYt",
    },
    HeteronymCase {
        word: "export",
        category: "stress_shift",
        sent_a: "Tea is a major export.",
        marker_a: "ˈɛk",
        sent_b: "They export fresh fruit.",
        marker_b: "ˈɔ",
    },
    HeteronymCase {
        word: "extract",
        category: "stress_shift",
        sent_a: "Add vanilla extract now.",
        marker_a: "ˈɛk",
        sent_b: "Dentists extract teeth.",
        marker_b: "ækt",
    },
    HeteronymCase {
        word: "impact",
        category: "stress_shift",
        sent_a: "Assess the full impact.",
        marker_a: "ˈɪm",
        sent_b: "Changes impact everyone.",
        marker_b: "ˈækt",
    },
    HeteronymCase {
        word: "import",
        category: "stress_shift",
        sent_a: "Wine is a common import.",
        marker_a: "ˈɪm",
        sent_b: "We import fine silk.",
        marker_b: "ˈɔ",
    },
    HeteronymCase {
        word: "incense",
        category: "stress_shift",
        sent_a: "Light the sweet incense.",
        marker_a: "ˈɪn",
        sent_b: "That will incense them.",
        marker_b: "sˈɛ",
    },
    HeteronymCase {
        word: "increase",
        category: "stress_shift",
        sent_a: "Saw a sharp increase.",
        marker_a: "ˈɪn",
        sent_b: "Prices increase yearly.",
        marker_b: "ˈi",
    },
    HeteronymCase {
        word: "insert",
        category: "stress_shift",
        sent_a: "Read the paper insert.",
        marker_a: "ˈɪn",
        sent_b: "Please insert the key.",
        marker_b: "sˈɜ",
    },
    HeteronymCase {
        word: "insult",
        category: "stress_shift",
        sent_a: "That was a cruel insult.",
        marker_a: "ˈɪn",
        sent_b: "Do not insult guests.",
        marker_b: "sˈʌ",
    },
    HeteronymCase {
        word: "intern",
        category: "stress_shift",
        sent_a: "The intern learned fast.",
        marker_a: "ˈɪn",
        sent_b: "They intern suspects.",
        marker_b: "tˈɜ",
    },
    HeteronymCase {
        word: "offset",
        category: "stress_shift",
        sent_a: "Measure the small offset.",
        marker_a: "ˈɔf",
        sent_b: "Savings offset the cost.",
        marker_b: "sˈɛ",
    },
    HeteronymCase {
        word: "outlaw",
        category: "stress_shift",
        sent_a: "The outlaw rode away.",
        marker_a: "ˈW",
        sent_b: "Courts outlaw fraud.",
        marker_b: "lˈɔ",
    },
    HeteronymCase {
        word: "overflow",
        category: "stress_shift",
        sent_a: "Catch the water overflow.",
        marker_a: "ˈOvə",
        sent_b: "Rivers overflow in spring.",
        marker_b: "flˈO",
    },
    HeteronymCase {
        word: "overlap",
        category: "stress_shift",
        sent_a: "Notice the small overlap.",
        marker_a: "ˈO",
        sent_b: "Two shifts overlap today.",
        marker_b: "ˈæp",
    },
    HeteronymCase {
        word: "overthrow",
        category: "stress_shift",
        sent_a: "The overthrow was swift.",
        marker_a: "ˈOvə",
        sent_b: "Rebels overthrow kings.",
        marker_b: "θɹˈO",
    },
    HeteronymCase {
        word: "perfect",
        category: "stress_shift",
        sent_a: "It was a perfect score.",
        marker_a: "pˈɜ",
        sent_b: "Practice to perfect it.",
        marker_b: "fˈɛ",
    },
    HeteronymCase {
        word: "perfume",
        category: "stress_shift",
        sent_a: "She wears light perfume.",
        marker_a: "pˈɜ",
        sent_b: "Roses perfume the room.",
        marker_b: "ˈu",
    },
    HeteronymCase {
        word: "permit",
        category: "stress_shift",
        sent_a: "Show your park permit.",
        marker_a: "pˈɜ",
        sent_b: "Rules permit one bag.",
        marker_b: "ˈɪ",
    },
    HeteronymCase {
        word: "pervert",
        category: "stress_shift",
        sent_a: "Arrest the bad pervert.",
        marker_a: "pˈɜ",
        sent_b: "Do not pervert the truth.",
        marker_b: "vˈɜ",
    },
    HeteronymCase {
        word: "prefix",
        category: "stress_shift",
        sent_a: "Add a short prefix.",
        marker_a: "pɹˈi",
        sent_b: "Prefix each file name.",
        marker_b: "ˈɪ",
    },
    HeteronymCase {
        word: "progress",
        category: "stress_shift",
        sent_a: "Track our steady progress.",
        marker_a: "pɹˈɑ",
        sent_b: "We progress each week.",
        marker_b: "ˈɛ",
    },
    HeteronymCase {
        word: "protest",
        category: "stress_shift",
        sent_a: "The protest stayed calm.",
        marker_a: "pɹˈO",
        sent_b: "Citizens protest taxes.",
        marker_b: "tˈɛ",
    },
    HeteronymCase {
        word: "rebel",
        category: "stress_shift",
        sent_a: "A young rebel spoke up.",
        marker_a: "ɹˈɛ",
        sent_b: "Students rebel often.",
        marker_b: "bˈɛ",
    },
    HeteronymCase {
        word: "recall",
        category: "stress_shift",
        sent_a: "They issued a recall.",
        marker_a: "ɹˈi",
        sent_b: "I recall that summer.",
        marker_b: "ˈɔ",
    },
    HeteronymCase {
        word: "recount",
        category: "stress_shift",
        sent_a: "Demand a full recount.",
        marker_a: "ɹˈi",
        sent_b: "She will recount events.",
        marker_b: "ˈW",
    },
    HeteronymCase {
        word: "refund",
        category: "stress_shift",
        sent_a: "Ask for a cash refund.",
        marker_a: "ɹˈi",
        sent_b: "They refund the ticket.",
        marker_b: "ˈʌ",
    },
    HeteronymCase {
        word: "reject",
        category: "stress_shift",
        sent_a: "Toss out the reject.",
        marker_a: "ɹˈi",
        sent_b: "They reject weak bids.",
        marker_b: "ʤˈɛ",
    },
    HeteronymCase {
        word: "segment",
        category: "stress_shift",
        sent_a: "Watch the next segment.",
        marker_a: "sˈɛ",
        sent_b: "We segment the market.",
        marker_b: "mˈɛ",
    },
    HeteronymCase {
        word: "suspect",
        category: "stress_shift",
        sent_a: "Question the prime suspect.",
        marker_a: "sˈʌs",
        sent_b: "I suspect a mistake.",
        marker_b: "pˈɛ",
    },
    HeteronymCase {
        word: "transfer",
        category: "stress_shift",
        sent_a: "Wire a bank transfer.",
        marker_a: "ˈæns",
        sent_b: "Please transfer my call.",
        marker_b: "fˈɜ",
    },
    HeteronymCase {
        word: "transport",
        category: "stress_shift",
        sent_a: "Public transport is fast.",
        marker_a: "ˈæns",
        sent_b: "Trucks transport grain.",
        marker_b: "ˈɔ",
    },
    HeteronymCase {
        word: "upset",
        category: "stress_shift",
        sent_a: "What a huge upset.",
        marker_a: "ˈʌp",
        sent_b: "Do not upset the dog.",
        marker_b: "sˈɛ",
    },
    HeteronymCase {
        word: "combine",
        category: "stress_shift",
        sent_a: "Drive the red combine.",
        marker_a: "kˈɑm",
        sent_b: "Combine flour and eggs.",
        marker_b: "ˈI",
    },
    HeteronymCase {
        word: "commune",
        category: "stress_shift",
        sent_a: "Visit the old commune.",
        marker_a: "kˈɑm",
        sent_b: "Commune with nature.",
        marker_b: "ˈu",
    },
    // --- Additional noun/verb stress shifts (5) ---
    HeteronymCase {
        word: "compact",
        category: "stress_shift",
        sent_a: "She opened her compact.",
        marker_a: "kˈɑm",
        sent_b: "Compact the loose soil.",
        marker_b: "ˈækt",
    },
    HeteronymCase {
        word: "compound",
        category: "stress_shift",
        sent_a: "Guard the walled compound.",
        marker_a: "kˈɑm",
        sent_b: "Do not compound errors.",
        marker_b: "ˈW",
    },
    HeteronymCase {
        word: "compress",
        category: "stress_shift",
        sent_a: "Apply a cold compress.",
        marker_a: "kˈɑm",
        sent_b: "Compress the audio file.",
        marker_b: "ˈɛ",
    },
    HeteronymCase {
        word: "console",
        category: "stress_shift",
        sent_a: "Clean the game console.",
        marker_a: "kˈɑn",
        sent_b: "Console the sad child.",
        marker_b: "ˈO",
    },
    HeteronymCase {
        word: "survey",
        category: "stress_shift",
        sent_a: "Fill out the short survey.",
        marker_a: "sˈɜ",
        sent_b: "Survey the wide valley.",
        marker_b: "vˈA",
    },
    // --- -ate adj/noun vs verb (20) ---
    HeteronymCase {
        word: "separate",
        category: "ate_pos",
        sent_a: "Keep them in separate bins.",
        marker_a: "ət",
        sent_b: "Please separate the colors.",
        marker_b: "At",
    },
    HeteronymCase {
        word: "graduate",
        category: "ate_pos",
        sent_a: "Meet the recent graduate.",
        marker_a: "ət",
        sent_b: "She will graduate in June.",
        marker_b: "At",
    },
    HeteronymCase {
        word: "estimate",
        category: "ate_pos",
        sent_a: "Give a rough estimate.",
        marker_a: "ət",
        sent_b: "Try to estimate the cost.",
        marker_b: "At",
    },
    HeteronymCase {
        word: "alternate",
        category: "ate_pos",
        sent_a: "Take an alternate route.",
        marker_a: "ət",
        sent_b: "They alternate turns daily.",
        marker_b: "At",
    },
    HeteronymCase {
        word: "animate",
        category: "ate_pos",
        sent_a: "Trees are animate things.",
        marker_a: "ət",
        sent_b: "Artists animate the scene.",
        marker_b: "At",
    },
    HeteronymCase {
        word: "appropriate",
        category: "ate_pos",
        sent_a: "Wear appropriate shoes.",
        marker_a: "ət",
        sent_b: "They appropriate new funds.",
        marker_b: "At",
    },
    HeteronymCase {
        word: "approximate",
        category: "ate_pos",
        sent_a: "Give an approximate time.",
        marker_a: "ət",
        sent_b: "Curves approximate lines.",
        marker_b: "At",
    },
    HeteronymCase {
        word: "articulate",
        category: "ate_pos",
        sent_a: "An articulate guide spoke.",
        marker_a: "ət",
        sent_b: "Articulate each word well.",
        marker_b: "At",
    },
    HeteronymCase {
        word: "associate",
        category: "ate_pos",
        sent_a: "Call my sales associate.",
        marker_a: "ət",
        sent_b: "I associate snow with fun.",
        marker_b: "At",
    },
    HeteronymCase {
        word: "attribute",
        category: "ate_pos",
        sent_a: "Patience is a key attribute.",
        marker_a: "ˈæ",
        sent_b: "They attribute it to luck.",
        marker_b: "At",
    },
    HeteronymCase {
        word: "consummate",
        category: "ate_pos",
        sent_a: "She is a consummate host.",
        marker_a: "ət",
        sent_b: "They consummate the deal.",
        marker_b: "At",
    },
    HeteronymCase {
        word: "coordinate",
        category: "ate_pos",
        sent_a: "Plot each map coordinate.",
        marker_a: "ət",
        sent_b: "Coordinate the team plan.",
        marker_b: "At",
    },
    HeteronymCase {
        word: "delegate",
        category: "ate_pos",
        sent_a: "The delegate voted yes.",
        marker_a: "ət",
        sent_b: "Delegate the small tasks.",
        marker_b: "At",
    },
    HeteronymCase {
        word: "deliberate",
        category: "ate_pos",
        sent_a: "It was a deliberate act.",
        marker_a: "ət",
        sent_b: "Jurors deliberate for hours.",
        marker_b: "At",
    },
    HeteronymCase {
        word: "designate",
        category: "ate_pos",
        sent_a: "The designate took office.",
        marker_a: "ət",
        sent_b: "Designate a team leader.",
        marker_b: "At",
    },
    HeteronymCase {
        word: "duplicate",
        category: "ate_pos",
        sent_a: "Save a duplicate copy.",
        marker_a: "ət",
        sent_b: "Do not duplicate the work.",
        marker_b: "At",
    },
    HeteronymCase {
        word: "elaborate",
        category: "ate_pos",
        sent_a: "Build an elaborate plan.",
        marker_a: "ət",
        sent_b: "Please elaborate on that.",
        marker_b: "At",
    },
    HeteronymCase {
        word: "intimate",
        category: "ate_pos",
        sent_a: "An intimate dinner followed.",
        marker_a: "ət",
        sent_b: "Did he intimate a change?",
        marker_b: "At",
    },
    HeteronymCase {
        word: "moderate",
        category: "ate_pos",
        sent_a: "Keep a moderate pace.",
        marker_a: "ət",
        sent_b: "She will moderate the panel.",
        marker_b: "At",
    },
    HeteronymCase {
        word: "predicate",
        category: "ate_pos",
        sent_a: "Find the sentence predicate.",
        marker_a: "ət",
        sent_b: "Predicate plans on facts.",
        marker_b: "At",
    },
];

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn find_us_files() -> Option<(PathBuf, PathBuf)> {
    let root = repo_root();
    for dir in [
        root.join(".local/scratch/kokoro-model/en-us"),
        root.join(".local/cache/phonemis-data/en-us"),
        root.join("../../scratch/kokoro-model/en-us"),
        root.join("../../cache/phonemis-data/en-us"),
    ] {
        let lex = dir.join("lexicon_full.json");
        let g2p = dir.join("phonemizer_en_us.bin");
        if lex.is_file() && g2p.is_file() {
            return Some((lex, g2p));
        }
    }
    None
}

fn word_phonemes_with_rules(
    ph: &EnglishPhonemizer,
    sentence: &str,
    target_word: &str,
    context_rules: bool,
) -> String {
    let norm = normalize_english(sentence, &NormalizeOptions::english_default());
    let out = ph.phonemize_normalized_with_rules(&norm, context_rules);
    for w in &out.words {
        let src = &sentence[w.span.start..w.span.end];
        if src
            .trim_matches(|c: char| !c.is_alphabetic())
            .eq_ignore_ascii_case(target_word)
        {
            return fix_kokoro_phonemes(&w.phonemes);
        }
    }
    fix_kokoro_phonemes(&out.phonemes)
}

fn word_phonemes(ph: &EnglishPhonemizer, sentence: &str, target_word: &str) -> String {
    word_phonemes_with_rules(ph, sentence, target_word, false)
}

#[test]
fn heteronym_list_has_at_least_100_unique_pairs() {
    assert!(
        HETERONYMS.len() >= 100,
        "expected >= 100 heteronyms, got {}",
        HETERONYMS.len()
    );
    let mut seen = HashSet::new();
    for h in HETERONYMS {
        assert!(seen.insert(h.word), "duplicate heteronym '{}'", h.word);
        assert!(!h.sent_a.is_empty() && !h.sent_b.is_empty());
        assert!(!h.marker_a.is_empty() && !h.marker_b.is_empty());
        assert_ne!(
            h.marker_a, h.marker_b,
            "markers must differ for '{}'",
            h.word
        );
    }
}

#[test]
fn heteronyms_error_rate_without_tagger() {
    let Some((us_lex, us_g2p)) = find_us_files() else {
        eprintln!("SKIP: heteronyms_error_rate_without_tagger (en-us files not found)");
        return;
    };
    let ph = EnglishPhonemizer::load(EnglishAccent::Us, &us_lex, &us_g2p).expect("load US");

    let mut total_words = 0usize;
    let mut total_readings = 0usize;
    let mut right = 0usize;
    let mut wrong = 0usize;
    let mut both_matched = 0usize;
    let mut neither_matched = 0usize;

    let mut cats: std::collections::BTreeMap<&'static str, (usize, usize, usize)> =
        std::collections::BTreeMap::new();

    for h in HETERONYMS {
        total_words += 1;
        total_readings += 2;
        let ipa_a = word_phonemes(&ph, h.sent_a, h.word);
        let ipa_b = word_phonemes(&ph, h.sent_b, h.word);
        let ok_a = ipa_a.contains(h.marker_a);
        let ok_b = ipa_b.contains(h.marker_b);

        let entry = cats.entry(h.category).or_insert((0, 0, 0));
        entry.0 += 2;
        if ok_a {
            right += 1;
            entry.1 += 1;
        } else {
            wrong += 1;
            entry.2 += 1;
        }
        if ok_b {
            right += 1;
            entry.1 += 1;
        } else {
            wrong += 1;
            entry.2 += 1;
        }
        if ok_a && ok_b {
            both_matched += 1;
            eprintln!(
                "  [both   ] {:12} ({:15}): a={ipa_a} (want {}) | b={ipa_b} (want {})",
                h.word, h.category, h.marker_a, h.marker_b
            );
        } else if !ok_a && !ok_b {
            neither_matched += 1;
            eprintln!(
                "  [neither] {:12} ({:15}): a={ipa_a} (want {}) | b={ipa_b} (want {})",
                h.word, h.category, h.marker_a, h.marker_b
            );
        }
    }

    let err_pct = (wrong as f64 / total_readings as f64) * 100.0;
    println!();
    println!("=== Heteronym Evaluation (US, tagger-free) ===");
    println!(
        "Total words: {total_words} | Total readings: {total_readings} | Right: {right} | Wrong: {wrong} | Error rate: {err_pct:.1}%"
    );
    println!(
        "Both right: {both_matched} | One right (expected tagger-free): {} | Neither right (marker mismatch): {neither_matched}",
        total_words - both_matched - neither_matched
    );
    println!("Category breakdown:");
    for (cat, (tot, r, w)) in &cats {
        let cpct = (*w as f64 / *tot as f64) * 100.0;
        println!("  {cat:18}: total={tot:3} right={r:3} wrong={w:3} err={cpct:.1}%");
    }

    assert!(total_words >= 100);
    assert_eq!(right + wrong, total_readings);
}

#[test]
fn heteronyms_error_rate_with_context_rules() {
    let Some((us_lex, us_g2p)) = find_us_files() else {
        eprintln!("SKIP: heteronyms_error_rate_with_context_rules (en-us files not found)");
        return;
    };
    let ph = EnglishPhonemizer::load(EnglishAccent::Us, &us_lex, &us_g2p).expect("load US");

    let mut total_readings = 0usize;
    let mut wrong_off = 0usize;
    let mut wrong_on = 0usize;
    let mut fixed = 0usize;
    let mut broken = 0usize;
    let mut both_right_on = 0usize;
    let mut cats: std::collections::BTreeMap<&'static str, (usize, usize, usize, usize, usize)> =
        std::collections::BTreeMap::new();

    for h in HETERONYMS {
        total_readings += 2;
        let off_a = word_phonemes_with_rules(&ph, h.sent_a, h.word, false).contains(h.marker_a);
        let off_b = word_phonemes_with_rules(&ph, h.sent_b, h.word, false).contains(h.marker_b);
        let on_a_ipa = word_phonemes_with_rules(&ph, h.sent_a, h.word, true);
        let on_b_ipa = word_phonemes_with_rules(&ph, h.sent_b, h.word, true);
        let on_a = on_a_ipa.contains(h.marker_a);
        let on_b = on_b_ipa.contains(h.marker_b);

        let entry = cats.entry(h.category).or_insert((0, 0, 0, 0, 0));
        entry.0 += 2;
        for (ok_off, ok_on, tag, ipa, want) in [
            (off_a, on_a, "a", &on_a_ipa, h.marker_a),
            (off_b, on_b, "b", &on_b_ipa, h.marker_b),
        ] {
            if !ok_off {
                wrong_off += 1;
                entry.1 += 1;
            }
            if !ok_on {
                wrong_on += 1;
                entry.2 += 1;
            }
            if !ok_off && ok_on {
                fixed += 1;
                entry.3 += 1;
            } else if ok_off && !ok_on {
                broken += 1;
                entry.4 += 1;
                eprintln!("  [BROKEN ] {:12} ({tag}): got={ipa} want={want}", h.word);
            }
        }
        if on_a && on_b {
            both_right_on += 1;
        }
    }

    let err_off_pct = (wrong_off as f64 / total_readings as f64) * 100.0;
    let err_on_pct = (wrong_on as f64 / total_readings as f64) * 100.0;
    println!();
    println!("=== Heteronym Evaluation (US, rules OFF vs ON) ===");
    println!(
        "Total readings: {total_readings} | OFF wrong: {wrong_off} ({err_off_pct:.1}%) | ON wrong: {wrong_on} ({err_on_pct:.1}%) | Fixed: {fixed} | Broken: {broken} | Both right ON: {both_right_on}/{}",
        HETERONYMS.len()
    );
    for (cat, (tot, woff, won, fx, brk)) in &cats {
        println!(
            "  {cat:18}: tot={tot:3} off_err={:4.1}% ({woff:2}) -> on_err={:4.1}% ({won:2}) | fixed={fx:2} broken={brk}",
            (*woff as f64 / *tot as f64) * 100.0,
            (*won as f64 / *tot as f64) * 100.0
        );
    }

    assert!(
        fixed > broken,
        "context rules must fix more heteronyms than they break"
    );
    assert!(
        wrong_on < wrong_off,
        "context rules must reduce heteronym errors"
    );
}
