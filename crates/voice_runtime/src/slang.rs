//! Incoming Voice Slang Detector, Curated Multilingual Glossary & Multi-Source Web Lookup.
//!
//! 100% pure-Rust port of `translator/slang_lookup.py` (using `ureq` for strict HTTPS allowlisted
//! background web lookup).
//!
//! PipeHub-style zero-API-key **Web Slang RAG**: a bounded 2-worker background retriever queries
//! Wiktionary, Urban Dictionary, DuckDuckGo HTML web search and Reddit public JSON search (strict
//! `<= 2.5 s` HTTP timeouts), scores every snippet for relevance against `(term, lang, sentence)`,
//! rejects spam/unrelated definitions, and distills a crisp English meaning plus a `<= 6` word
//! HY-MT1.5 Terminology-Intervention gloss. Validated discoveries are persisted durably
//! (`sync_all` + atomic rename) so future utterances resolve offline instantly.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

pub const USER_AGENT: &str = "VoiceLiveTranslator/1.0 (local-desktop-slang-helper)";
pub const MAX_WEB_BYTES: usize = 131_072; // 128 KB strict cap on read-only JSON responses
pub const MAX_WEB_HTML_BYTES: usize = 196_608; // 192 KB strict cap on search-result HTML pages
pub const MISS_TTL_SECS: u64 = 7 * 24 * 3600; // 7 days
pub const SLANG_CACHE_SCHEMA_VERSION: u32 = 4;
/// Strict per-request HTTP timeout (connect + read) for every web RAG source.
pub const WEB_HTTP_TIMEOUT_MS: u64 = 2500;
/// Overall per-term retrieval budget across all sources (background worker only).
pub const RAG_TERM_DEADLINE_MS: u64 = 6500;
/// Minimum relevance score for a web snippet to be accepted as a slang meaning.
pub const RAG_MIN_SCORE: f32 = 3.0;
/// Maximum gloss length (words) fed into HY-MT1.5 Terminology Intervention.
pub const RAG_GLOSS_MAX_WORDS: usize = 6;
/// Maximum queued background web jobs (excess jobs are dropped — never blocks live audio).
pub const MAX_PENDING_WEB_JOBS: usize = 12;
/// A source that fails (blocked / rate-limited / offline) is skipped briefly before retrying.
const SOURCE_BACKOFF_SECS: u64 = 45;

pub const ALLOWED_WEB_HOSTS: &[&str] = &[
    "en.wiktionary.org",
    "en.wikipedia.org",
    "fr.wiktionary.org",
    "th.wiktionary.org",
    "ja.wiktionary.org",
    "ko.wiktionary.org",
    "es.wiktionary.org",
    "de.wiktionary.org",
    "zh.wiktionary.org",
    "api.urbandictionary.com",
    "html.duckduckgo.com",
    "www.reddit.com",
];

const WIKT_SLANG_CATS: &[&str] = &[
    "slang",
    "colloquial",
    "informal",
    "verlan",
    "internet",
    "meme",
    "vulgar",
    "neologism",
    "argot",
    "humorous",
    "derogatory",
    "youth",
];

const SPACED_LANGS: &[&str] = &[
    "English",
    "French",
    "Spanish",
    "German",
    "Italian",
    "Portuguese",
    "Indonesian",
    "Malay",
    "Tagalog",
    "Filipino",
    "Vietnamese",
    "Turkish",
    "Polish",
    "Dutch",
    "Swedish",
    "Danish",
    "Finnish",
    "Russian",
    "Hindi",
];

/// Slang highlight note matching `src/translator.rs`'s `SlangNote` wire schema while carrying the
/// short `literal` / MT gloss for HY-MT1.5 Terminology Intervention on curated entries.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlangNote {
    pub term: String,
    #[serde(default, alias = "gloss")]
    pub literal: String,
    pub meaning: String,
    #[serde(default)]
    pub lang: String,
    #[serde(default)]
    pub source: String,
}

impl SlangNote {
    /// Clean single-phrase gloss for HY-MT1.5 Terminology Intervention: curated `"slang"` entries,
    /// plus relevance-validated `"web RAG (...)"` discoveries whose gloss is a crisp `<= 6` word
    /// phrase. Legacy noisy `"web (...)"` tooltip notes NEVER poison translation.
    pub fn mt_glossary_pair(&self) -> Option<(&str, &str)> {
        let gloss = self.literal.split('/').next().unwrap_or("").trim();
        if gloss.is_empty() {
            return None;
        }
        if self.source == "slang" || (self.is_web_rag() && is_clean_rag_gloss(gloss)) {
            Some((self.term.as_str(), gloss))
        } else {
            None
        }
    }

    /// True for notes discovered by the multi-source web RAG pipeline.
    pub fn is_web_rag(&self) -> bool {
        self.source.starts_with("web RAG")
    }
}

/// A RAG gloss is usable for MT only when short, plain and free of truncation/markup artifacts.
pub fn is_clean_rag_gloss(gloss: &str) -> bool {
    let g = gloss.trim();
    let words = g.split_whitespace().count();
    (1..=RAG_GLOSS_MAX_WORDS).contains(&words)
        && g.chars().count() <= 48
        && g.chars().any(char::is_alphabetic)
        && !g.contains('…')
        && !g.contains("http")
        && !g.contains(['[', ']', '{', '}', '<', '>', '|', '#', '@'])
}

/// Extract `(term, gloss)` pairs (curated + validated web RAG) for HY-MT1.5 Terminology
/// Intervention. Returns empty for English source speech or legacy web-only tooltip notes.
pub fn extract_mt_glossary(notes: &[SlangNote], src_lang: &str) -> Vec<(String, String)> {
    if src_lang.eq_ignore_ascii_case("english") {
        return Vec::new();
    }
    notes
        .iter()
        .filter_map(|n| n.mt_glossary_pair().map(|(k, v)| (k.to_string(), v.to_string())))
        .take(5)
        .collect()
}

/// Curated glossary entry: `(term, literal/short_gloss_for_MT, rich_meaning_for_tooltip)`.
type BuiltinEntry = (&'static str, &'static str, &'static str);

const SLANG_THAI: &[BuiltinEntry] = &[
    ("เทเพื่อน", "flaked on friends", "Flaked on / ditched friends at the last minute (lit. 'poured out friends')"),
    ("ปังมากแม่", "totally slaying", "Totally slaying / iconic / next-level awesome ('แม่' = queen/icon, not 'mom')"),
    ("น่ารักเกินปุยมุ้ย", "way too cute", "Playful Thai slang for 'isn't that way too cute?!'"),
    ("ไม่ไหวจะเคลียร์", "totally hopeless", "Beyond saving / too much to even deal with"),
    ("ช็อตฟีล", "killed the vibe", "Mood killer / suddenly ruined the whole vibe"),
    ("ช็อตฟิล", "killed the vibe", "Mood killer / suddenly ruined the whole vibe"),
    ("แกงหม้อใหญ่", "pulled a huge prank", "Set someone up / pulled a massive prank on them"),
    ("หัวร้อน", "tilted and raging", "Tilted / raging / losing your cool (gaming & everyday slang)"),
    ("ตึงจัด", "insanely cracked", "Super sweaty / cracked / insanely skilled or intense"),
    ("ตัวตึง", "the absolute menace", "The cracked/hardcore top player or toughest person in the room"),
    ("โคตรเฟี้ยว", "super slick and awesome", "Super cool / slick / awesome"),
    ("เฟี้ยว", "super cool", "Cool / slick / stylish"),
    ("โคตรจึ้ง", "jaw-dropping", "Mind-blowingly stunning / jaw-droppingly good"),
    ("จึ้ง", "jaw-dropping", "Stunning / jaw-dropping / next-level amazing"),
    ("ปังมาก", "totally slaying", "Huge hit / slaying / fire"),
    ("ปัง", "fire / iconic", "Awesome / iconic / a huge hit (slang from 'bang')"),
    ("ป้ายยา", "hyped me into buying it", "Hard-selling / hyping something so much you want to buy it too"),
    ("สายเปย์", "big spender", "Someone who loves spoiling/paying for others"),
    ("ทัวร์ลง", "getting ratioed / canceled", "Getting swarmed by angry comments online (lit. 'tour bus arrives')"),
    ("ตัวแม่", "absolute icon", "Absolute queen / GOAT / top-tier expert at something"),
    ("ติดแกลม", "acting boujee", "Acting extra glamorous / boujee / fancy"),
    ("สู่ขิต", "done for / dead", "Totally dead / finished / RIP (humorous slang)"),
    ("จกตา", "total scam", "Fake / misleading / total clickbait or scam"),
    ("เอาเรื่อง", "goes super hard", "Impressive / serious / goes really hard"),
    ("สุดจัด", "next-level insane", "Next-level / absolute peak / insane"),
    ("โหดจัด", "insanely cracked", "Brutally good / insanely skilled"),
    ("ขิง", "flexing", "Flexing / bragging / showing off (Thai slang, not 'ginger')"),
    ("แกง", "pranking / roasting", "Pranking, teasing, or setting someone up (Thai slang, not 'curry')"),
    ("เท", "ditched / ghosted", "Ditched, flaked on, or ghosted someone"),
    ("บ้ง", "total flop", "Total fail / flop / cringe mess"),
    ("นก", "got rejected", "Missed out / got curved or friendzoned"),
    ("ตึง", "cracked / intense", "Sweaty / intense / insanely skilled"),
    ("แบก", "carrying the team", "Carrying the whole team / doing all the work"),
    ("แจก", "feeding / throwing", "Feeding kills / throwing the match"),
    ("เกรียน", "trolling / toxic kid", "Trolling / being an annoying toxic griefer"),
    ("อ่อม", "dry and boring", "Low-energy / dry / underwhelming / dead vibe"),
    ("เริ่ด", "fabulous / fire", "Fabulous / awesome / top-tier"),
    ("ลำไย", "annoying / dragging on", "Annoying / tedious / dragging things out (not 'longan' fruit)"),
    ("โป๊ะแตก", "got caught red-handed", "Got exposed / caught in a lie"),
    ("โป๊ะ", "exposed / busted", "Accidentally slipped up / got exposed"),
    ("มโน", "delulu / imagining things", "Being delusional / making things up in your head"),
    ("นอยด์", "paranoid / overthinking", "Overthinking / feeling anxious or bummed out"),
    ("ฟิน", "pure bliss", "Super satisfying / pure euphoria (from 'finale')"),
    ("ต้าว", "adorable little one", "Cute affectionate slang term ('little cutie')"),
    ("เด๋อ", "clumsy / goofy", "Goofy / scatterbrained / awkwardly funny"),
    ("กาว", "tripping / unhinged", "Unhinged / absurd / acting like you're tripping"),
    ("เบียว", "chuunibyou / edgy", "Being overly dramatic or edgy anime-protagonist style"),
    ("ฉ่ำ", "super satisfying / loaded", "Rich / lush / super satisfying or abundant"),
    ("จอย", "vibing / down to join", "Chill / fun / down to hang out (from 'enjoy')"),
    ("วีน", "snapping / raging", "Throwing a fit / snapping angrily"),
    ("เหวอ", "stunned / speechless", "Caught completely off guard / stunned"),
    ("เนียน", "smooth / sneaky", "Super smooth / blending in seamlessly"),
    ("ตุย", "dead / wiped out", "Dead / knocked out / exhausted (cute slang for dying)"),
    ("ชิบหาย", "screwed / crazy", "Intense expletive: 'holy crap / completely screwed'"),
    ("มึง", "dude / you", "Blunt/intimate 'you' among close friends (or heated argument)"),
    ("กู", "I / me", "Blunt/intimate 'I' among close friends"),
    ("วะ", "man / bro", "Casual emphatic sentence-ending particle (like 'man' / 'bro')"),
    ("เกิ้น", "way too much", "Way over the top / ridiculously much (slang from 'เกิน')"),
    ("ส่อง", "stalking / lurking", "Lurking on someone's profile / checking them out"),
];

const SLANG_FRENCH: &[BuiltinEntry] = &[
    ("claqué au sol", "total trash", "Absolute garbage / completely terrible (lit. 'slammed to the ground')"),
    ("claquée au sol", "total trash", "Absolute garbage / completely terrible (lit. 'slammed to the ground')"),
    ("avoir le seum", "super salty", "To be super salty, mad, or frustrated ('seum' from Arabic 'venom')"),
    ("j'ai le seum", "I'm so salty", "I'm super salty / frustrated / mad about it"),
    ("trop le seum", "so salty", "Way too salty / super frustrated"),
    ("le seum", "super salty", "Being salty, bitter, or frustrated (French street slang)"),
    ("le somme", "super salty", "Spoken slang 'le seum' — being salty, bitter, or frustrated"),
    ("seum", "salt / frustration", "Frustration, saltiness, or rage (from Arabic 'semm' = venom)"),
    ("c'est carré", "all set / clean", "All good / solid / locked in / super clean"),
    ("de ouf", "insanely / like crazy", "Crazy / insanely much (verlan of 'fou' = crazy)"),
    ("balle perdue", "catching strays", "Catching a stray insult out of nowhere (lit. 'stray bullet')"),
    ("en sueur", "sweating bullets", "Panicking / sweating hard / stressed out"),
    ("faux plan", "flaked out", "Flaking / ditching plans at the last second"),
    ("trop chaud", "insanely good / down", "Either 'insanely skilled' or 'totally down for it'"),
    ("n'importe quoi", "total nonsense", "Complete nonsense / ridiculous"),
    ("la flemme", "can't be bothered", "Total laziness / zero motivation to do it"),
    ("wesh", "yo / what's up", "Yo / hey / what the heck?! (multi-use French slang from Algerian Arabic)"),
    ("frérot", "bro", "Bro / close buddy (affectionate slang from 'frère')"),
    ("chelou", "sketchy / weird", "Shady, sketchy, or weird (verlan of 'louche')"),
    ("chokbar", "blown away / shocked", "Shocked / stunned / mind blown (French Gen-Z slang from 'choqué')"),
    ("balek", "don't care", "Couldn't care less (contraction of 'je m'en bats les couilles')"),
    ("osef", "who cares", "Don't care / whatever ('on s'en fout')"),
    ("askip", "apparently / supposedly", "Apparently / rumors say ('à ce qu'il paraît')"),
    ("dinguerie", "total madness", "Something insanely crazy, wild, or unbelievable"),
    ("pépite", "absolute gem", "An absolute gem / banger / top-tier find"),
    ("claqué", "washed / trash", "Trash, washed up, or dead tired"),
    ("vénère", "furious / mad", "Pissed off / mad (verlan of 'énervé')"),
    ("relou", "super annoying", "Annoying / painful to deal with (verlan of 'lourd')"),
    ("chanmé", "wicked / awesome", "Awesome / sick (verlan of 'méchant')"),
    ("kiffer", "love / vibe with", "To really love, enjoy, or vibe with something"),
    ("kiffe", "love / vibe with", "Really loves / enjoys it"),
    ("ouf", "crazy / insane", "Crazy / wild / awesome (verlan of 'fou')"),
    ("meuf", "girl / chick", "Girl / woman / girlfriend (verlan of 'femme')"),
    ("keuf", "cop", "Police officer / cop (verlan of 'flic')"),
    ("daron", "dad", "Dad / father (French slang)"),
    ("daronne", "mom", "Mom / mother (French slang)"),
    ("le sang", "my day-one bro", "Ride-or-die close friend (lit. 'the blood')"),
    ("flemme", "too lazy", "Laziness / not feeling like doing something"),
    ("carré", "solid / clean", "Clean, solid, well-handled, or all set"),
    ("abusé", "way too much / broken", "Ridiculous / OP / over the top"),
    ("stylé", "super sick / stylish", "Cool / stylish / clean"),
    ("grave", "totally / for real", "Totally / seriously / 100% agree"),
    ("tarpin", "hella / super", "Hella / super / tons of (Marseille/Southern French slang)"),
    ("sah", "for real / honestly", "Honestly / for real (from Arabic 'truth')"),
    ("bg", "good-looking / legend", "'Beau gosse' — handsome, cool, or legend (often used playfully to friends)"),
    ("boug", "guy / dude", "Guy / dude (Antillean-origin French slang)"),
    ("pote", "buddy / mate", "Close friend / buddy"),
    ("reuf", "bro", "Brother / bro (verlan of 'frère')"),
    ("reum", "mom", "Mom (verlan of 'mère')"),
    ("cimer", "thanks", "Thanks (verlan of 'merci')"),
    ("teuf", "party", "Party / rave (verlan of 'fête')"),
    ("zarbi", "weird", "Weird / bizarre (verlan of 'bizarre')"),
    ("boloss", "clown / noob", "Loser / noob / easy target"),
    ("mytho", "liar / cap", "Liar / capping / making stuff up"),
    ("mythonner", "capping / lying", "Lying / bullshitting"),
    ("charo", "player / tryhard", "Player / relentless chaser (from 'charognard')"),
    ("charbonner", "grinding hard", "Grinding / working super hard"),
    ("bader", "spiraling / feeling down", "Having a bad trip / feeling down or anxious"),
    ("aigri", "bitter / hater", "Bitter / salty hater"),
    ("nimp", "nonsense", "Short for 'n'importe quoi' — total nonsense"),
    ("mdr", "LOL", "'Mort de rire' — dying of laughter / LOL"),
    ("ptdr", "LMAO", "'Pété de rire' — laughing my ass off"),
    ("tmtc", "you already know", "'Toi-même tu sais' — you already know"),
    ("masterclass", "absolute masterpiece", "Flawless 10/10 performance / play"),
    ("gênant", "super cringe", "Awkward / cringe"),
    ("banger", "absolute banger", "Top-tier hit / insane play"),
];

const SLANG_JAPANESE: &[BuiltinEntry] = &[
    ("草生える", "hilarious LOL", "Dying laughing / LOL (lit. 'grass grows', from 'www' looking like grass)"),
    ("草不可避", "can't stop laughing", "Guaranteed LOL / impossible not to laugh"),
    ("マジやばい", "seriously crazy", "Seriously insane / wild / awesome or bad depending on tone"),
    ("ガチでウケる", "genuinely hilarious", "Actually hilarious / cracking me up"),
    ("ワンチャン", "maybe / one shot", "There's a chance / maybe (from 'one chance')"),
    ("てぇてぇ", "so wholesome / precious", "Overwhelmingly wholesome / precious (VTuber/anime fandom slang)"),
    ("やばい", "crazy / insane", "Wild / awesome / terrible (context-dependent universal slang)"),
    ("ヤバい", "crazy / insane", "Wild / awesome / terrible (context-dependent universal slang)"),
    ("草", "LOL", "LOL / hilarious (from 'www' = warau = laugh, looking like blades of grass)"),
    ("マジ", "for real / seriously", "Seriously / no cap / for real"),
    ("ガチ", "deadass / hardcore", "Dead serious / hardcore / legit"),
    ("エモい", "hits right in the feels", "Deeply nostalgic, aesthetic, or emotional"),
    ("推し", "favorite / bias", "Your favorite idol, character, streamer, or main"),
    ("尊い", "so precious / peak", "So wholesome/amazing you can barely handle it"),
    ("詰んだ", "completely cooked", "Checkmated / totally screwed / no way out"),
    ("沼", "hooked / rabbit hole", "Obsessed / trapped deep in a hobby or fandom (lit. 'swamp')"),
    ("神回", "god-tier episode", "Legendary 10/10 episode or match"),
    ("陰キャ", "introvert / loner", "Quiet / introverted nerd vibe"),
    ("陽キャ", "extrovert / popular kid", "Outgoing / high-energy extrovert vibe"),
    ("ウケる", "hilarious", "So funny / cracking me up"),
    ("キモい", "gross / creepy", "Disgusting / creepy / cringe"),
    ("うざい", "super annoying", "Annoying / get lost"),
    ("ぴえん", "sadge / sobbing", "Cute playful crying/sadge expression"),
    ("それな", "facts / so true", "True that / facts / exactly"),
    ("わろた", "LMAO", "Laughed out loud / LMAO"),
    ("ワロタ", "LMAO", "Laughed out loud / LMAO"),
    ("地雷", "red flag / landmine", "Walking red flag / toxic trigger"),
    ("マウント", "flexing / one-upping", "Trying to flex superiority over someone"),
    ("炎上", "getting canceled", "Blowing up in internet controversy (lit. 'going up in flames')"),
    ("おつ", "GG / good work", "Good game / thanks for the stream ('otsukaresama')"),
];

const SLANG_KOREAN: &[BuiltinEntry] = &[
    ("완전 망했", "totally cooked", "Completely ruined / totally screwed"),
    ("개빡치", "furious / tilted", "Super pissed off / tilted as hell"),
    ("빡치", "pissed off", "Mad / tilted / annoyed"),
    ("핵노잼", "dead boring", "Extremely unfunny / painfully boring"),
    ("노잼", "boring / unfunny", "Not fun / boring"),
    ("꿀잼", "super fun", "Hilarious / super entertaining (lit. 'honey fun')"),
    ("킹받", "infuriatingly annoying", "So annoying it makes you mad (meme slang from 'king' + 'mad')"),
    ("갑분싸", "killed the vibe", "Suddenly killed the mood / awkward silence"),
    ("레전드", "absolute legend", "Legendary / unreal / iconic moment"),
    ("갓생", "peak productive life", "Living a super disciplined, productive 'god-tier' life"),
    ("존맛", "insanely delicious", "Ridiculously tasty / bussin food"),
    ("멘붕", "mental boom", "Total mental breakdown / tilted (from 'mental collapse')"),
    ("캐리", "hard carry", "Carrying the team / saving the game"),
    ("트롤", "trolling / throwing", "Throwing the match / griefing"),
    ("어그로", "baiting / drawing aggro", "Baiting attention or starting drama"),
    ("인싸", "social butterfly", "Popular insider / extrovert"),
    ("아싸", "loner / outsider", "Quiet outsider / homebody"),
    ("대박", "insane / huge", "Awesome / crazy / jackpot"),
    ("현타", "post-hype reality check", "Sudden wave of emptiness / 'what am I doing with my life' moment"),
    ("뇌절", "dragging the joke too far", "Overdoing a joke until it gets cringe"),
    ("억까", "forced hating", "Unfairly hating / nitpicking for no reason"),
    ("지림", "mind-blowing / cracked", "So good it's jaw-dropping"),
    ("개꿀", "free / super sweet", "Super easy / sweet deal / effortless win"),
    ("실화냐", "no way that's real", "Is this actually real?! / no way"),
    ("존버", "holding out / diamond hands", "Stubbornly holding on / refusing to give up"),
    ("미쳤다", "insane / crazy", "Insane / crazy / unbelievable (positive hype or shocked)"),
    ("궁극기", "ultimate ability", "Ultimate ability ('ult' in gaming)"),
    ("ㅋㅋ", "LOL", "Korean laughter text/slang (keukeu = haha/LOL)"),
];

const SLANG_SPANISH: &[BuiltinEntry] = &[
    ("no mames", "no way / stop messing around", "No freaking way / are you kidding me?! (Mexican slang)"),
    ("no manches", "no way / come on", "No way / are you kidding me?! (casual Mexican slang, milder than 'no mames')"),
    ("qué onda", "what's up", "What's up / how's it going (Latin American slang)"),
    ("la neta", "for real / honestly", "Honestly / the real truth (Mexican slang)"),
    ("qué pedo", "what's up / what the heck", "What's up / what's going on?! (casual Mexican slang)"),
    ("me la suda", "I don't care at all", "I couldn't care less (Spanish slang)"),
    ("wey", "dude / bro", "Dude / bro / buddy (Mexican slang, also 'güey')"),
    ("güey", "dude / bro", "Dude / bro / buddy (Mexican slang)"),
    ("chido", "cool / awesome", "Cool / dope / awesome (Mexican slang)"),
    ("neta", "for real", "Really / seriously / no cap"),
    ("chamba", "work / job", "Job / work / the grind (Latin American slang)"),
    ("brutal", "insane / sick", "Mind-blowing / sick / crazy good"),
    ("hostia", "damn / holy crap", "Exclamation of shock: 'damn! / holy crap!' (Spain)"),
    ("mola", "rocks / is cool", "It's awesome / really cool (Spain)"),
    ("flipar", "freaking out / amazed", "Blowing your mind / freaking out (Spain)"),
    ("chévere", "awesome / cool", "Cool / great / chill (Latin America)"),
    ("bacán", "awesome / dope", "Cool / awesome (Andean/Chilean slang)"),
    ("parce", "bro / buddy", "Close friend / bro (Colombian slang)"),
    ("pana", "buddy / bro", "Close friend / homie (Venezuelan/Caribbean slang)"),
    ("boludo", "dude / idiot", "Dude / bro (or 'idiot' depending on tone — Argentine slang)"),
    ("crack", "absolute legend", "Pro / superstar / legend at something"),
];

const SLANG_CHINESE: &[BuiltinEntry] = &[
    ("绝绝子", "absolutely fire", "Next-level amazing / iconic"),
    ("破防", "tilted / hit a nerve", "Emotional defense broken — tilted, hurt, or deeply moved"),
    ("摆烂", "giving up / letting it rot", "Intentionally giving up and not trying anymore"),
    ("躺平", "lying flat / chilling", "Opting out of the rat race to just chill"),
    ("内卷", "rat-race grinding", "Hyper-competitive exhausting grind"),
    ("社死", "dying of embarrassment", "Social death — peak public embarrassment"),
    ("真香", "ate my words", "Hated it at first, now totally hooked"),
    ("yyds", "the GOAT", "'Yong Yuan De Shen' — eternal god / GOAT"),
    ("666", "insane play / sick", "Smooth / awesome / cracked play ('liu liu liu')"),
    ("牛逼", "badass / insane", "Badass / insanely impressive"),
    ("离谱", "absurd / unreal", "Outrageous / makes zero sense"),
    ("下头", "total turn-off", "Instant mood killer / gave me the ick"),
    ("上头", "hooked / tilted", "Super addicted / hyped / getting carried away"),
    ("吃瓜", "watching the drama", "Grabbing popcorn to watch gossip/drama"),
    ("绷不住", "can't keep a straight face", "Losing it / about to burst out laughing or crying"),
    ("拉胯", "dropped the ball", "Underperformed / totally flopped"),
    ("整活", "doing wild antics", "Pulling stunts / creating chaotic content"),
    ("超扯", "completely ridiculous", "Totally absurd / unreal / wild (Taiwanese Mandarin slang)"),
    ("扯淡", "total nonsense", "Bullshit / complete nonsense"),
    ("偷大龙", "sneaking Baron / Dragon", "Stealing Baron/Dragon boss right under the enemy's nose (MOBA slang)"),
    ("打野", "jungler", "Jungler role / farming jungle camps (MOBA slang)"),
];

const SLANG_CANTONESE: &[BuiltinEntry] = &[
    ("搞乜鬼", "what the hell are you doing", "What the heck / what on earth are you doing? (Cantonese slang)"),
    ("痴線", "crazy / out of your mind", "Insane / crazy / nuts (Cantonese slang)"),
    ("屈機", "totally OP / broken", "Ridiculously overpowered / unfair / cracked (Hong Kong gaming slang)"),
    ("廢柴", "total deadweight / trash", "Useless / deadweight / trash player (Cantonese slang)"),
    ("收皮", "shut up / get wrecked", "Shut up / quit it / get lost (blunt Cantonese slang)"),
    ("瀨嘢", "screwed up big time", "Got into deep trouble / totally messed up (Cantonese slang)"),
    ("吹水", "chatting / bullshitting", "Casual chatting, shooting the breeze, or exaggerating (Cantonese slang)"),
    ("頂你", "damn you / come on", "Exasperated 'come on man / screw you' among friends (Cantonese)"),
    ("冇眼睇", "can't even watch this", "Too cringe or painful to even look at (Cantonese slang)"),
    ("大佬", "bro / boss", "Bro / dude / boss (addressing a friend or exasperated 'come on man')"),
    ("咩料", "what's the deal", "What's going on / what kind of move is that? (Cantonese slang)"),
    ("唔係掛", "no way / seriously", "No way / are you serious?! (Cantonese expression of disbelief)"),
    ("hea", "slacking / chilling", "Slacking off, chilling lazily, or half-assing it (Hong Kong slang)"),
    ("chur", "super intense / grinding", "Ultra-intense, rushed, or nonstop grinding (Hong Kong slang)"),
];

const SLANG_INDONESIAN: &[BuiltinEntry] = &[
    ("parah banget", "insanely bad / crazy", "Super extreme / ridiculously bad or wild (Indonesian slang)"),
    ("parah", "crazy / wild", "Extreme / messed up / wild (Indonesian slang)"),
    ("gabut", "bored out of my mind", "Having nothing to do / super bored (from 'gaji buta')"),
    ("baper", "taking it too personally", "Getting overly emotional or taking a joke personally ('bawa perasaan')"),
    ("gaje", "makes no sense", "Random / confusing / makes zero sense ('gak jelas')"),
    ("kepo", "super nosy", "Being overly curious / nosy about everyone's business"),
    ("santuy", "chill / relaxed", "Chill / take it easy / no stress (slang from 'santai')"),
    ("mager", "too lazy to move", "Can't be bothered / too lazy to get up ('malas gerak')"),
    ("anjay", "whoa / damn", "Whoa / sick / damn! (hyped Indonesian exclamation)"),
    ("gokil", "crazy / awesome", "Wild / crazy / insanely cool (Indonesian slang)"),
    ("lebay", "way too dramatic", "Overreacting / extra / overly dramatic"),
    ("gercep", "super quick / move fast", "Fast response / move quickly ('gerak cepat')"),
    ("mantul", "super solid / awesome", "Awesome / totally solid ('mantap betul')"),
    ("bucin", "total simp", "Hopelessly whipped / simping ('budak cinta')"),
    ("wkwk", "HAHA / LOL", "Indonesian laughter slang (wkwkwk = LOL)"),
];

const SLANG_TAGALOG: &[BuiltinEntry] = &[
    ("wait lang", "hold on a sec", "Hold on / wait a second (Taglish everyday phrase)"),
    ("sandali lang", "just a sec", "Just a moment / wait a second"),
    ("sobrang", "super / insanely", "Extremely / way too much (intensifier in Tagalog/Taglish)"),
    ("sana all", "must be nice / wish that were me", "Must be nice / I wish everyone had that luck (Filipino slang)"),
    ("charot", "just kidding", "Just kidding / JK (Filipino slang)"),
    ("lodi", "idol / legend", "Idol / legend / pro (backwards slang of 'idol')"),
    ("petmalu", "insanely awesome", "Sick / awesome / wicked (slang inversion of 'malupit')"),
    ("awit", "oof / painful", "Oof / that hurts / tragic ('aw, ang sakit')"),
    ("grabe", "crazy / intense", "Wild / extreme / unbelievable"),
    ("palag", "down to fight / bring it", "Ready to brawl / down to fight / bring it on (gaming slang)"),
    ("olats", "total loss / got wrecked", "Lost / wrecked / defeated (slang inversion of 'talo')"),
    ("bawi", "bounce back / comeback", "Make a comeback / recover next round (Filipino gaming slang)"),
    ("tara", "let's go", "Let's go / come on"),
    ("pre", "bro / dude", "Bro / buddy (short for 'pare')"),
    // --- Modern Filipino / Taglish / Pinoy internet & gaming slang ---
    ("sana ol", "must be nice", "Must be nice / lucky them (variant of 'sana all')"),
    ("naol", "must be nice", "Must be nice / I wish that were me (short for 'sana all')"),
    ("omsim", "exactly / for real", "Exactly / for real (inverted 'mismo')"),
    ("dasurv", "you deserve it", "You deserve it / well-deserved (from English 'deserve')"),
    ("lods", "idol / boss", "Idol / boss / buddy (short for 'lodi', affectionate address)"),
    ("umay", "so sick of it", "Fed up / sick of it / too much of the same thing"),
    ("sayang", "what a waste", "What a waste / too bad / such a shame"),
    ("kilig", "giddy butterflies", "Giddy romantic butterflies / swooning feeling"),
    ("nakakakilig", "so swoon-worthy", "So sweet it gives you butterflies"),
    ("gigil", "overwhelmed with cuteness", "Urge to squeeze something cute / overwhelming frustration"),
    ("tropa", "squad / crew", "Friend group / squad / barkada"),
    ("barkada", "squad / friend group", "Close group of friends / squad"),
    ("chika", "gossip / tea", "Gossip / chit-chat / the tea"),
    ("marites", "gossip queen", "Nosy gossiper (from 'Mare, ano ang latest?')"),
    ("jowa", "boyfriend / girlfriend", "Romantic partner / boyfriend / girlfriend"),
    ("walwal", "getting wasted", "Drinking hard / getting wasted"),
    ("laftrip", "hilarious", "Super hilarious / a laugh trip"),
    ("eme", "just kidding / whatever", "Just kidding / filler for nonsense (Filipino gay lingo)"),
    ("chos", "just kidding", "Just kidding / JK (variant of 'charot')"),
    ("char", "just kidding", "Just kidding (short for 'charot')"),
    ("keri", "can handle it", "Can handle it / manageable (from English 'carry')"),
    ("keri lang", "it's manageable", "It's fine / I can handle it"),
    ("beshie", "bestie", "Best friend / bestie"),
    ("bes", "bestie", "Best friend / bestie (short for 'beshie')"),
    ("mars", "sis / girl", "Sis / girl (from 'mare', friendly address)"),
    ("pare", "bro / dude", "Bro / buddy / mate"),
    ("tol", "bro", "Bro / brother (short for 'utol')"),
    ("utol", "bro / sibling", "Brother / sibling / close buddy"),
    ("erpat", "dad / old man", "Dad / father (inverted slang)"),
    ("ermat", "mom", "Mom / mother (inverted slang)"),
    ("werpa", "power / you got this", "Power! / you got this (inverted 'power')"),
    ("astig", "cool / badass", "Cool / tough / badass"),
    ("lupet", "sick / awesome", "Awesome / insanely good (from 'malupit')"),
    ("solid", "awesome / legit", "Awesome / great / legit (Taglish praise)"),
    ("ganern", "like that", "Like that / that's how it is (playful 'ganoon')"),
    ("nganga", "left hanging / got nothing", "Left empty-handed / got nothing"),
    ("bitin", "left wanting more", "Left hanging / not enough / wanting more"),
    ("bongga", "fabulous", "Fabulous / extravagant / over-the-top"),
    ("havey", "nailed it / funny", "A hit / it landed / funny (opposite of 'waley')"),
    ("waley", "flopped / nothing", "Flopped / fell flat / nothing (from 'wala')"),
    ("pabebe", "acting cutesy", "Acting cutesy / pa-baby / attention-seeking"),
    ("plastik", "fake person", "Two-faced / fake friend"),
    ("paasa", "giving false hope", "Someone who leads you on / gives false hope"),
    ("hugot", "heartfelt line", "Emotional / heartbreak-inspired line"),
    ("basag", "shut down / roasted", "Shut down / burned / roasted"),
    ("rapsa", "delicious / great", "Delicious / so good (inverted 'sarap')"),
    ("chibog", "food / chow", "Food / chow / let's eat"),
    ("tsibog", "food / chow", "Food / chow / let's eat"),
    ("lafang", "eat / chow down", "Eat / pig out"),
    ("gora", "let's go", "Let's go / go for it"),
    ("deins", "no / not", "No / not (inverted 'hindi')"),
    ("nomo", "drink", "Drink / drinking session (inverted 'inom')"),
    ("tagay", "drink up / your shot", "Drink up / your turn to take a shot"),
    ("jeje", "cringey / tacky", "Tacky / cringey (from 'jejemon')"),
    ("jejemon", "cringey texter", "Person with tacky over-stylized texting"),
    ("lowbat", "drained / exhausted", "Exhausted / out of energy"),
    ("bahala na", "come what may", "Come what may / whatever happens"),
    ("hay nako", "oh my gosh", "Oh my gosh / ugh (exasperation)"),
    ("ay nako", "oh my gosh", "Oh my gosh / oh no"),
    ("kaloka", "crazy / insane", "Crazy / maddening (from 'nakakaloka')"),
    ("nakakaloka", "driving me crazy", "Driving me crazy / mind-blowing"),
    ("shookt", "shocked", "Shocked / stunned"),
    ("sobra", "too much / so", "Too much / extremely"),
    ("ang lala", "so bad / intense", "So bad / extreme / intense"),
    ("lala", "intense / severe", "Intense / severe / out of hand"),
    ("pikon", "sore loser", "Easily annoyed / sore loser"),
    ("talo", "lost", "Lost / defeated"),
    ("panalo", "winner / won", "Winner / it's a win"),
    ("ez lang", "so easy", "So easy / no sweat (Taglish gaming)"),
    ("push mo yan", "go for it", "Go for it / keep going"),
    ("g na", "I'm game", "I'm game / let's do it (G = game)"),
    ("g ka", "are you game", "Are you down? (G = game)"),
    ("labyu", "love you", "Love you (casual)"),
    ("mumshie", "mom / sis", "Mommy / sis (affectionate address)"),
    ("kups", "jerk", "Jerk / scumbag (short for 'kupal')"),
    ("bwisit", "annoying / damn it", "Annoying / damn it (exasperation)"),
    ("petmalu lodi", "awesome idol", "Awesome idol (praise combo)"),
];

const SLANG_HINDI: &[BuiltinEntry] = &[
    ("एकदम कड़क", "super sick / fire", "Next-level awesome / top-tier (Hindi slang, lit. 'super crisp/strong')"),
    ("फोड़ दिया", "totally crushed it", "Nailed it / dominated completely (Hindi slang, lit. 'smashed it')"),
    ("लग गए", "totally screwed", "Screwed / cooked / in big trouble (colloquial Hindi)"),
    ("कसम से", "I swear / for real", "Swear to god / dead serious (Hindi everyday emphasis)"),
    ("बवाल", "absolute chaos / insane", "Wild / insanely awesome or chaotic (Hindi slang)"),
    ("झक्कास", "awesome / super cool", "Awesome / slick / fantastic (Mumbai Hindi slang)"),
    ("भौकाल", "pure aura / menace", "Massive clout / flexing / intimidating presence (North Indian slang)"),
    ("जुगाड़", "clever hack / workaround", "Resourceful DIY hack or improvised fix (Hindi slang)"),
    ("कांड", "wild disaster / incident", "Big mess / crazy stunt / scandal (colloquial Hindi)"),
    ("पंगा", "picking a fight / trouble", "Beef / trouble / messing with someone (Hindi slang)"),
    ("गजब", "insane / incredible", "Unbelievable / amazing / wild (Hindi slang)"),
    ("यार", "dude / mate", "Bro / buddy / man (affectionate casual Hindi)"),
];

const SLANG_ENGLISH: &[BuiltinEntry] = &[
    ("no cap", "for real / no lie", "For real / not lying / 100% honest"),
    ("no ways", "no way / seriously", "No way / are you serious?! (South African English slang)"),
    ("say less", "got it / I'm in", "Say no more — I completely understand and I'm down"),
    ("crash out", "lose it completely", "To snap / go completely reckless or rage out"),
    ("rent free", "obsessing over it", "Living in someone's head constantly without trying"),
    ("on god", "I swear / for real", "Swearing you're telling the absolute truth"),
    ("capping", "lying / exaggerating", "Lying, bluffing, or exaggerating"),
    ("cooked", "totally screwed", "Done for / doomed / completely outplayed (or 'let him cook' = let him do his thing)"),
    ("lowkey", "kinda / secretly", "Quietly, subtly, or honestly kind of"),
    ("highkey", "openly / very much", "100% openly / blatantly / very much"),
    ("deadass", "dead serious", "100% serious / genuinely / not joking"),
    ("tilted", "raging / off-game", "Frustrated/angry to the point it hurts your gameplay"),
    ("sweaty", "tryharding", "Playing ultra-hardcore/tryhard in a casual lobby"),
    ("cracked", "insanely skilled", "Unbelievably skilled / playing out of their mind"),
    ("clutched", "pulled off the win under pressure", "Won a high-pressure round against the odds"),
    ("clutch", "came through under pressure", "Pulling off a huge win in a high-pressure final moment"),
    ("goated", "greatest of all time", "Legendary / GOAT-tier / unmatched"),
    ("rizz", "charisma / charm", "Natural charm or flirting game (from 'charisma')"),
    ("delulu", "delusional", "Playfully delusional / wildly unrealistic"),
    ("sus", "suspicious / sketchy", "Suspicious / shady (popularized by Among Us)"),
    ("ghosted", "vanished without replying", "Suddenly cut off all contact with zero explanation"),
    ("glazing", "over-praising / sucking up", "Excessively hyping, flattering, or dick-riding someone"),
    ("ratio", "out-liked / owned online", "Getting way more likes on a clapback reply than the original post"),
    ("that's mid", "that's mediocre", "Average, overhyped, or underwhelming"),
    ("so mid", "so mediocre", "Average, overhyped, or underwhelming"),
    ("bussin", "insanely good", "Really delicious / top-tier awesome"),
    ("salty", "bitter / mad", "Bitter, upset, or holding a grudge after losing"),
    ("inting", "feeding / throwing", "Intentionally feeding kills or playing recklessly"),
    ("griefing", "sabotaging teammates", "Deliberately trolling or ruining the game for others"),
    ("malding", "fuming mad", "So mad you're going bald (mad + balding)"),
    ("copium", "delusional coping", "Making up excuses to cope with a loss"),
    ("based", "bold and unapologetic", "Confidently true to yourself / good take"),
    ("smurf", "high-rank alt account", "A top-tier player using a low-rank account to stomp beginners"),
    ("whiffed", "completely missed", "Totally missed an easy shot or ability"),
    ("finna", "about to", "Going to / about to (slang contraction of 'fixing to')"),
    ("yeet", "launch / throw hard", "Throw something forcefully or excitedly"),
    ("skibidi", "wild / goofy meme slang", "Gen-Alpha internet meme slang (context-dependent: cool, bad, or chaotic)"),
    ("bru", "bro / mate", "Bro / buddy (South African English slang)"),
    // --- Modern Gen-Z / internet / gaming slang ---
    ("sheesh", "wow / damn", "Wow / damn (hype or disbelief reaction)"),
    ("slay", "crushed it", "Crushed it / looked amazing"),
    ("no crumbs", "flawless", "Did it flawlessly ('ate and left no crumbs')"),
    ("ngl", "not gonna lie", "Not gonna lie / honestly"),
    ("fr fr", "for real", "For real, for real / seriously"),
    ("istg", "I swear to god", "I swear to god"),
    ("bffr", "be serious", "Be for real / be serious"),
    ("aura farming", "posing to look cool", "Deliberately acting to look cool"),
    ("mogging", "outshining", "Outshining someone in looks/status"),
    ("mogged", "outshone", "Got outshone in looks/status"),
    ("looksmaxxing", "improving looks", "Maximizing physical attractiveness"),
    ("gyatt", "whoa / damn", "Exclamation of surprise (often about a curvy body)"),
    ("fanum tax", "stealing food", "Taking a bite of a friend's food"),
    ("sigma", "lone wolf", "Self-reliant lone-wolf archetype (meme)"),
    ("npc", "mindless background person", "Someone acting robotic / unoriginal"),
    ("touch grass", "go outside", "Go outside / log off the internet"),
    ("main character", "center of attention", "Acting like the protagonist of life"),
    ("it's giving", "it looks like", "It has the vibe of / it looks like"),
    ("caught in 4k", "caught red-handed", "Caught with undeniable proof"),
    ("simp", "overly devoted", "Someone overly devoted to a crush"),
    ("periodt", "end of discussion", "Period / end of discussion"),
    ("spill the tea", "share the gossip", "Share the gossip"),
    ("hits different", "feels special", "Feels uniquely better"),
    ("vibe check", "mood check", "Checking someone's mood / energy"),
    ("situationship", "undefined relationship", "Romantic relationship without a label"),
    ("the ick", "sudden turn-off", "Sudden feeling of disgust toward a crush"),
    ("unc", "old guy", "Older guy / uncle (teasing someone for being old)"),
    ("lock in", "focus up", "Get fully focused"),
    ("locked in", "fully focused", "Fully focused / in the zone"),
    ("opp", "enemy / rival", "Opponent / enemy"),
    ("opps", "enemies / rivals", "Opponents / enemies"),
    ("big w", "huge win", "A huge win"),
    ("massive l", "huge loss", "A huge loss"),
    ("take the l", "accept the loss", "Accept the loss"),
    ("ggwp", "good game well played", "Good game, well played"),
    ("gg", "good game / it's over", "Good game / it's over"),
    ("ez", "easy", "Easy / effortless win (taunt)"),
    ("poggers", "awesome / hype", "Awesome / hype (Twitch emote)"),
    ("pog", "awesome / hype", "Awesome / hype (Twitch emote)"),
    ("kekw", "LOL", "Laughing hard (Twitch emote)"),
    ("hopium", "unrealistic hope", "Unrealistic hope (opposite of copium)"),
    ("nerfed", "weakened", "Weakened by a patch / got weaker"),
    ("buffed", "strengthened", "Strengthened by a patch"),
    ("one-tapped", "killed in one shot", "Killed with a single headshot"),
    ("third partied", "ambushed mid-fight", "Attacked by a third team mid-fight"),
    ("ratted", "hid and camped", "Played sneaky/hidden to survive"),
    ("pubstomp", "crush casual players", "Dominate casual players"),
    ("tryhard", "overly serious player", "Playing way too seriously"),
    ("noob", "newbie", "Newbie / unskilled player"),
    ("bussin bussin", "super delicious", "Extremely good / delicious"),
    ("mid af", "super mediocre", "Extremely mediocre"),
    ("yapping", "talking nonsense", "Talking too much / rambling"),
    ("yap", "ramble", "Talk too much / ramble"),
    ("brainrot", "mind-numbing content", "Low-quality addictive internet content"),
    ("oomf", "one of my followers", "One of my followers / mutual"),
    ("pick me", "attention seeker", "Someone seeking validation by putting others down"),
];

const COMMON_STOP: &[&str] = &[
    // English everyday words (never waste a web lookup on these)
    "the", "and", "that", "this", "with", "from", "have", "what", "your", "just", "they", "them",
    "were", "been", "will", "would", "could", "should", "about", "there", "their", "where", "when",
    "which", "right", "think", "going", "know", "like", "really", "actually", "please", "thank",
    "thanks", "hello", "wait", "second", "minute", "minutes", "okay", "yeah", "everyone", "people",
    "something", "nothing", "everything", "because", "before", "after", "again", "still", "never",
    "always", "maybe", "doing", "check", "first", "group", "left", "time", "timer", "runs", "hear",
    "sound", "voice", "microphone", "muted", "doorway", "footsteps", "corner", "round", "game",
    "literally", "tried", "trying", "whole", "while", "someone", "anyone", "nobody", "around",
    "through", "without", "between", "behind", "better", "pretty", "little", "things", "thing",
    "getting", "looking", "coming", "saying", "playing", "talking", "making", "taking", "giving",
    "working", "calling", "feeling", "watching", "waiting", "walking", "running", "thinking",
    "wanting", "needing", "probably", "totally", "honestly", "basically", "seriously", "definitely",
    "anyway", "though", "enough", "already", "another", "other", "these", "those", "every",
    "great", "good", "best", "worst", "much", "many", "more", "most", "some", "very", "also", "then",
    "than", "into", "onto", "over", "under", "down", "back", "here", "make", "take", "come", "look",
    "want", "give", "tell", "need", "feel", "keep", "play", "move", "live", "stop", "start", "help",
    "whatever", "whenever", "wherever", "however", "usually", "normally", "sometimes",
    "side", "mainland", "country", "countries", "friend", "friends", "friendly", "person",
    "funny", "laughing", "embarrassed", "dodge", "boot", "camp", "seconds", "hours",
    "today", "tonight", "tomorrow", "yesterday", "morning", "evening", "different", "same", "kind",
    "sort", "point", "place", "world", "house", "room", "games", "match", "team",
    "mute", "for", "guys", "noise", "noisy", "background", "five", "four", "three", "two", "one",
    "ten", "six", "seven", "eight", "nine", "twelve", "internet", "lag", "lagging", "reconnect",
    "discord", "server", "docker", "logs", "production", "crash", "crashed", "bro", "dude", "mate",
    "hold", "pull", "push", "speak", "speaker", "headset", "audio",
    "signal", "laptop", "tower", "lane", "boss", "raid", "carry", "support", "level", "ping",
    // French
    "bonjour", "salut", "merci", "beaucoup", "comment", "pourquoi", "quand", "avec", "dans", "pour",
    "mais", "donc", "alors", "aussi", "très", "bien", "plus", "moins", "tout", "tous", "cette",
    "notre", "votre", "leurs", "suis", "sommes", "êtes", "sont", "était", "avoir", "faire", "aller",
    "dire", "voir", "savoir", "pouvoir", "vouloir", "venir", "prendre", "parler", "attend", "attends",
    "moment", "micro", "coupe", "coupé", "partie", "maintenant", "toujours", "jamais", "rien",
    "truc", "trop", "frère", "chose", "comme", "même", "fait", "vais", "allez", "peux", "veut",
    // Spanish
    "hola", "gracias", "bueno", "buena", "como", "cómo", "donde", "dónde", "cuando", "porque",
    "para", "pero", "todo", "todos", "esta", "este", "esto", "ahora", "mismo", "necesito", "ayuda",
    "espera", "minuto", "escuchas", "punto", "ronda", "siguiente", "puedes", "quiero",
];

/// Solid common-English vocabulary stoplist: ordinary words that must NEVER be sent to Urban
/// Dictionary / web RAG (e.g. `timber`, `water`, `button`, `ears` from verbatim Taglish output).
const COMMON_ENGLISH: &[&str] = &[
    "timber", "wood", "water", "table", "tables", "chair", "house", "houses", "home", "friend",
    "place", "places", "people", "sound", "sounds", "button", "buttons", "ear", "ears", "eye",
    "eyes", "hand", "hands", "head", "face", "body", "heart", "mind", "door", "window", "floor",
    "wall", "roof", "street", "road", "city", "town", "school", "work", "office", "money", "food",
    "rice", "bread", "meat", "fish", "chicken", "coffee", "milk", "beer", "drink", "drinks",
    "phone", "computer", "screen", "mouse", "keyboard", "camera", "video", "music", "song",
    "movie", "show", "book", "paper", "pen", "car", "bus", "train", "plane", "bike", "ship",
    "boat", "tree", "trees", "forest", "river", "sea", "beach", "mountain", "rain", "sun",
    "moon", "star", "sky", "fire", "air", "earth", "stone", "rock", "metal", "glass", "plastic",
    "family", "mother", "father", "brother", "sister", "child", "children", "baby", "man",
    "woman", "men", "women", "boy", "girl", "kid", "kids", "name", "word", "words", "thing",
    "story", "question", "answer", "problem", "reason", "idea", "way", "part", "line", "end",
    "day", "days", "week", "month", "year", "years", "night", "hour", "life", "death", "love",
    "war", "peace", "power", "state", "government", "company", "business", "market", "price",
    "number", "color", "colour", "black", "white", "red", "blue", "green", "yellow", "small",
    "big", "large", "long", "short", "high", "low", "old", "new", "young", "hot", "cold", "warm",
    "open", "close", "closed", "full", "empty", "easy", "hard", "fast", "slow", "early", "late",
    "happy", "sad", "angry", "tired", "hungry", "sick", "ready", "sure", "true", "false", "real",
    "nice", "bad", "beautiful", "strong", "weak", "rich", "poor", "free", "safe", "wrong",
    "able", "possible", "important", "special", "simple", "clear", "dark", "light", "heavy",
    "taken", "away", "belonged", "belong", "left", "indefinitely", "prayer", "state", "tradition",
    "growing", "result", "happens", "happen", "happened", "accent", "southern", "northern",
    "accurate", "interesting", "understand", "understood", "nonsense", "same", "board", "smile",
    "paintings", "painting", "throw", "thrown", "cat", "dog", "idiot", "company", "amazing",
    "said", "says", "say", "told", "asked", "ask", "went", "gone", "came", "come", "made", "got",
    "get", "put", "set", "run", "ran", "see", "saw", "seen", "look", "find", "found", "use",
    "used", "try", "call", "called", "leave", "stay", "turn", "bring", "brought", "buy", "bought",
    "sell", "pay", "paid", "eat", "eating", "sleep", "sleeping", "wake", "walk", "sit", "stand",
    "read", "write", "wrote", "learn", "teach", "study", "remember", "forget", "forgot", "believe",
    "hope", "wish", "mean", "means", "meant", "talk", "listen", "watch", "wait", "waited", "open",
    "win", "won", "lose", "lost", "kill", "killed", "die", "died", "shoot", "shot", "hit", "fight",
    "build", "break", "broke", "broken", "fix", "fixed", "change", "changed", "send", "sent",
    "show", "showed", "follow", "lead", "carry", "drop", "pick", "catch", "caught", "cut",
    "clean", "cook", "drive", "ride", "fly", "swim", "sing", "dance", "laugh", "cry", "smell",
    "taste", "touch", "hear", "heard", "speak", "spoke", "answer", "meet", "met", "join", "share",
    "yes", "no", "not", "okay", "ok", "sorry", "well", "oh", "uh", "um", "hmm", "huh", "hey", "hi",
    "wow", "yeah", "yep", "nope", "alright", "cool", "fine", "good", "great", "thanks", "please",
    "our", "ours", "you", "your", "yours", "his", "her", "hers", "its", "we", "us", "they", "him",
    "she", "he", "it", "me", "my", "mine", "who", "whom", "whose", "why", "how", "all", "any",
    "each", "few", "both", "either", "neither", "own", "only", "even", "ever", "now", "soon",
    "once", "twice", "since", "until", "till", "upon", "within", "along", "across", "against",
    "among", "during", "near", "far", "off", "out", "inside", "outside", "above", "below",
    "can", "cannot", "can't", "don't", "doesn't", "didn't", "won't", "isn't", "aren't", "wasn't",
    "i'm", "you're", "it's", "that's", "there's", "let's", "what's", "he's", "she's", "we're",
    "they're", "i've", "i'll", "i'd", "you'll", "gonna", "wanna", "gotta", "kinda", "sorta",
    "let", "lets", "done", "did", "does", "was", "are", "has", "had", "may", "might", "must",
    "shall", "been", "being", "is", "am", "be", "an", "a", "to", "of", "in", "on", "at", "by",
    "or", "if", "so", "as", "up", "do", "go", "too", "yet", "nor", "per", "via", "etc",
    "hello", "goodbye", "bye", "welcome", "weather", "health", "doctor", "hospital", "church",
    "god", "lord", "king", "queen", "party", "parties", "holiday", "birthday", "gift", "news",
    "weapon", "gun", "guns", "enemy", "enemies", "player", "players", "map", "spawn", "site",
    "bomb", "heal", "healer", "tank", "damage", "skill", "skills", "quest", "loot", "item",
    "items", "chest", "key", "keys", "base", "zone", "storm", "circle", "squad", "duo", "solo",
    "left", "right", "front", "back", "middle", "top", "bottom", "north", "south", "east", "west",
    "norway", "china", "japan", "america", "philippines", "manila", "english", "chinese",
];

/// Tagalog / Filipino grammatical function words: never slang, never worth a web lookup.
const TAGALOG_FUNCTION_WORDS: &[&str] = &[
    "ang", "ng", "nang", "mga", "sa", "si", "ni", "kay", "na", "pa", "po", "opo", "ho", "oho",
    "ba", "nga", "naman", "lang", "lamang", "din", "rin", "daw", "raw", "pala", "muna", "kasi",
    "pero", "at", "o", "kung", "kapag", "pag", "dahil", "kaya", "para", "ako", "ikaw", "ka",
    "siya", "kami", "tayo", "kayo", "sila", "ko", "mo", "niya", "namin", "natin", "ninyo", "nila",
    "akin", "iyo", "kanya", "amin", "atin", "inyo", "kanila", "ito", "iyan", "iyon", "yan", "yun",
    "yung", "ung", "eto", "ayan", "ayun", "dito", "diyan", "dyan", "doon", "don", "hindi", "di",
    "oo", "wala", "walang", "meron", "mayroon", "may", "ano", "sino", "saan", "kailan", "bakit",
    "paano", "ilan", "magkano", "alin", "talaga", "sobrang", "sige", "sana", "diba", "ganun",
    "ganito", "ganyan", "lahat", "ngayon", "bukas", "kahapon", "mamaya", "gusto", "ayaw", "alam",
    "pwede", "puwede", "salamat", "kumusta", "kamusta", "eh", "ay", "ah", "oh", "uy", "hoy",
];

/// True for ordinary (non-slang) vocabulary that must never be sent to web dictionaries.
pub fn is_ordinary_word(word: &str) -> bool {
    let w = word.trim().to_lowercase();
    let w = w.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'');
    w.chars().count() < 2
        || w.chars().all(|c| c.is_ascii_digit())
        || COMMON_STOP.contains(&w)
        || COMMON_ENGLISH.contains(&w)
        || TAGALOG_FUNCTION_WORDS.contains(&w)
        || english_inflection_base(w).is_some_and(|b| COMMON_STOP.contains(&b) || COMMON_ENGLISH.contains(&b))
}

/// Strip a regular English inflection (`-s`, `-es`, `-ed`, `-ing`, `-er`, `-ly`) for stoplist checks.
fn english_inflection_base(w: &str) -> Option<&str> {
    for suf in ["ing", "ed", "es", "s", "er", "ly"] {
        if let Some(base) = w.strip_suffix(suf) {
            if base.chars().count() >= 3 {
                return Some(base);
            }
        }
    }
    None
}

/// Canonical language key for slang tables and cache keys (`Filipino`/`Taglish` -> `Tagalog`).
pub fn canonical_slang_lang(lang: &str) -> &str {
    let l = lang.trim();
    if l.eq_ignore_ascii_case("filipino") || l.eq_ignore_ascii_case("tagalog") || l.eq_ignore_ascii_case("taglish") {
        "Tagalog"
    } else if l.eq_ignore_ascii_case("english") {
        "English"
    } else {
        l
    }
}

// ---------------------------------------------------------------------------
// Elongated-word normalization (`sobraaaang` -> `sobrang`, `sheeeesh` -> `sheesh`)

/// Split a lowercase word into `(char, run_length)` runs.
fn char_runs(word: &str) -> Vec<(char, usize)> {
    let mut runs: Vec<(char, usize)> = Vec::new();
    for c in word.chars() {
        match runs.last_mut() {
            Some((pc, n)) if *pc == c => *n += 1,
            _ => runs.push((c, 1)),
        }
    }
    runs
}

/// Candidate kept-length plans for elongated runs (`len >= 3` collapses to 1 or 2 letters).
/// The first plan is the heuristic default: `e`/`o` keep 2 (`sheesh`, `sooo`->`soo`), others keep 1.
fn elongation_plans(runs: &[(char, usize)]) -> Vec<Vec<usize>> {
    let elong: Vec<usize> = runs
        .iter()
        .enumerate()
        .filter(|(_, (c, n))| *n >= 3 && c.is_alphabetic())
        .map(|(i, _)| i)
        .collect();
    let base: Vec<usize> = runs
        .iter()
        .map(|&(c, n)| if n >= 3 && c.is_alphabetic() { if matches!(c, 'e' | 'o') { 2 } else { 1 } } else { n })
        .collect();
    if elong.is_empty() {
        return vec![base];
    }
    let k = elong.len().min(3);
    let mut plans = vec![base.clone()];
    for mask in 0..(1usize << k) {
        let mut p = base.clone();
        for (bit, &ri) in elong.iter().take(k).enumerate() {
            p[ri] = if mask & (1 << bit) != 0 { 2 } else { 1 };
        }
        if !plans.contains(&p) {
            plans.push(p);
        }
    }
    plans
}

fn render_plan(runs: &[(char, usize)], plan: &[usize]) -> String {
    let mut s = String::new();
    for (&(c, _), &k) in runs.iter().zip(plan) {
        for _ in 0..k {
            s.push(c);
        }
    }
    s
}

fn has_elongation(word: &str) -> bool {
    char_runs(word).iter().any(|&(c, n)| n >= 3 && c.is_alphabetic())
}

/// Pick the best kept-length plan for a lowercase word: the first plan producing a known term,
/// else the heuristic default.
fn best_elongation_plan(word: &str, is_known: &dyn Fn(&str) -> bool) -> (Vec<(char, usize)>, Vec<usize>) {
    let runs = char_runs(word);
    let plans = elongation_plans(&runs);
    let chosen = plans
        .iter()
        .find(|p| is_known(&render_plan(&runs, p)))
        .unwrap_or(&plans[0])
        .clone();
    (runs, chosen)
}

/// Normalize an expressively elongated word (`sobraaaang` -> `sobrang`, `naolll` -> `naol`,
/// `sheeeesh` -> `sheesh`, `bussiiin` -> `bussin`) using `is_known` to resolve 1-vs-2 letters.
pub fn normalize_elongated_word(word: &str, is_known: &dyn Fn(&str) -> bool) -> String {
    let low = word.to_lowercase();
    if !has_elongation(&low) {
        return low;
    }
    let (runs, plan) = best_elongation_plan(&low, is_known);
    render_plan(&runs, &plan)
}

/// Lowercased text with elongations collapsed, plus a per-char map back to original char ranges.
struct NormText {
    text: String,
    map: Vec<(usize, usize)>,
    low_char_len: usize,
}

fn normalize_text_for_match(low: &str, is_known: &dyn Fn(&str) -> bool) -> NormText {
    let chars: Vec<char> = low.chars().collect();
    let mut out = NormText {
        text: String::with_capacity(low.len()),
        map: Vec::with_capacity(chars.len()),
        low_char_len: chars.len(),
    };
    let mut i = 0;
    while i < chars.len() {
        if !chars[i].is_alphabetic() {
            out.text.push(chars[i]);
            out.map.push((i, i + 1));
            i += 1;
            continue;
        }
        let start = i;
        while i < chars.len() && chars[i].is_alphabetic() {
            i += 1;
        }
        let tok: String = chars[start..i].iter().collect();
        if !has_elongation(&tok) {
            for (j, &c) in chars[start..i].iter().enumerate() {
                out.text.push(c);
                out.map.push((start + j, start + j + 1));
            }
            continue;
        }
        let (runs, plan) = best_elongation_plan(&tok, is_known);
        let mut pos = start;
        for (&(c, n), &k) in runs.iter().zip(&plan) {
            for j in 0..k {
                out.text.push(c);
                let end = if j + 1 == k { pos + n } else { pos + j + 1 };
                out.map.push((pos + j, end));
            }
            pos += n;
        }
    }
    out
}

impl NormText {
    /// Map a byte span inside `self.text` back to the original `src_text` substring.
    fn original_slice(&self, src_text: &str, s: usize, e: usize) -> String {
        if src_text.chars().count() != self.low_char_len {
            // Guard against Unicode case-expanding chars (e.g. Turkish 'İ', German 'ẞ').
            return self.text[s..e].to_string();
        }
        let cs = self.text[..s].chars().count();
        let ce = cs + self.text[s..e].chars().count();
        if ce == 0 || ce > self.map.len() {
            return self.text[s..e].to_string();
        }
        let (o_start, o_end) = (self.map[cs].0, self.map[ce - 1].1);
        let orig: String = src_text.chars().skip(o_start).take(o_end - o_start).collect();
        if orig.chars().count() == o_end - o_start {
            orig
        } else {
            self.text[s..e].to_string()
        }
    }
}

fn wikt_lang_code(lang: &str) -> Option<&'static str> {
    match lang {
        "English" => Some("en"),
        "French" => Some("fr"),
        "Thai" => Some("th"),
        "Japanese" => Some("ja"),
        "Korean" => Some("ko"),
        "Spanish" => Some("es"),
        "Chinese" | "Cantonese" => Some("zh"),
        "Indonesian" => Some("id"),
        "Malay" => Some("ms"),
        "Tagalog" | "Filipino" => Some("tl"),
        "German" => Some("de"),
        "Italian" => Some("it"),
        "Portuguese" => Some("pt"),
        "Russian" => Some("ru"),
        "Hindi" => Some("hi"),
        _ => None,
    }
}

fn builtin_for_lang(lang: &str) -> Option<&'static [BuiltinEntry]> {
    match lang {
        "Thai" => Some(SLANG_THAI),
        "French" => Some(SLANG_FRENCH),
        "Japanese" => Some(SLANG_JAPANESE),
        "Korean" => Some(SLANG_KOREAN),
        "Spanish" => Some(SLANG_SPANISH),
        "Chinese" => Some(SLANG_CHINESE),
        "Cantonese" => Some(SLANG_CANTONESE),
        "Indonesian" => Some(SLANG_INDONESIAN),
        "Tagalog" | "Filipino" => Some(SLANG_TAGALOG),
        "Hindi" => Some(SLANG_HINDI),
        "English" => Some(SLANG_ENGLISH),
        _ => None,
    }
}

fn langs_to_search(src_lang: &str) -> Vec<&'static str> {
    match src_lang {
        "Cantonese" => vec!["Cantonese", "Chinese", "English"],
        "Chinese" => vec!["Chinese", "Cantonese", "English"],
        "Filipino" | "Tagalog" => vec!["Tagalog", "English"],
        "Malay" | "Indonesian" => vec!["Indonesian", "English"],
        "Hindi" => vec!["Hindi", "English"],
        "Thai" => vec!["Thai", "English"],
        "French" => vec!["French", "English"],
        "Spanish" => vec!["Spanish", "English"],
        "Japanese" => vec!["Japanese", "English"],
        "Korean" => vec!["Korean", "English"],
        "German" => vec!["English"],
        "English" => vec!["English"],
        _ => Vec::new(),
    }
}

fn is_spaced_lang(lang: &str) -> bool {
    SPACED_LANGS.contains(&lang)
}

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// Find `needle` inside `haystack` (both already lowercased), enforcing Unicode word boundaries
/// `(?<!\w)...(?!\w)` when `word_bounded` is true. Returns `(byte_start, byte_end)` inside `haystack`.
fn find_span(haystack: &str, needle: &str, word_bounded: bool) -> Option<(usize, usize)> {
    if needle.is_empty() {
        return None;
    }
    let mut offset = 0;
    while offset <= haystack.len() {
        let rel = haystack[offset..].find(needle)?;
        let start = offset + rel;
        let end = start + needle.len();
        if !word_bounded {
            return Some((start, end));
        }
        let left_ok = start == 0
            || !haystack[..start]
                .chars()
                .next_back()
                .is_some_and(is_word_char);
        let right_ok = end == haystack.len()
            || !haystack[end..]
                .chars()
                .next()
                .is_some_and(is_word_char);
        if left_ok && right_ok {
            return Some((start, end));
        }
        let step = haystack[start..].chars().next().map_or(1, char::len_utf8);
        offset = start + step;
    }
    None
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Default `%APPDATA%\Voice\slang_cache.json` cache path (falls back to home / temp dir).
pub fn default_slang_cache_path() -> PathBuf {
    if let Ok(appdata) = std::env::var("APPDATA") {
        if !appdata.is_empty() {
            return PathBuf::from(appdata).join("Voice").join("slang_cache.json");
        }
    }
    if let Ok(home) = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")) {
        if !home.is_empty() {
            return PathBuf::from(home).join("slang_cache.json");
        }
    }
    std::env::temp_dir().join("slang_cache.json")
}

/// Validate that a URL uses strict `https://` and targets one of `ALLOWED_WEB_HOSTS`.
pub fn is_allowed_https_url(url: &str) -> bool {
    let Some(rest) = url.strip_prefix("https://") else {
        return false;
    };
    let authority = rest.split('/').next().unwrap_or("");
    let host = authority.split(':').next().unwrap_or("").to_ascii_lowercase();
    ALLOWED_WEB_HOSTS.iter().any(|&h| h == host)
}

fn percent_encode_uri(input: &str) -> String {
    let mut out = String::with_capacity(input.len() * 2);
    for b in input.bytes() {
        let keep = b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~');
        if keep {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{:02X}", b));
        }
    }
    out
}

fn clean_html(raw: &str) -> String {
    // Strip `<style>...</style>` and `<script>...</script>` blocks completely (Wiktionary REST API
    // embeds `.mw-parser-output { ... }` CSS blocks inside definition HTML!).
    let mut stripped = String::with_capacity(raw.len());
    let low = raw.to_ascii_lowercase();
    let mut i = 0;
    while i < raw.len() {
        if low[i..].starts_with("<style") {
            if let Some(end_rel) = low[i..].find("</style>") {
                i += end_rel + "</style>".len();
                continue;
            }
            break;
        }
        if low[i..].starts_with("<script") {
            if let Some(end_rel) = low[i..].find("</script>") {
                i += end_rel + "</script>".len();
                continue;
            }
            break;
        }
        let ch = raw[i..].chars().next().unwrap();
        stripped.push(ch);
        i += ch.len_utf8();
    }
    let mut no_tags = String::with_capacity(stripped.len());
    let mut in_tag = false;
    for ch in stripped.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => no_tags.push(ch),
            _ => {}
        }
    }
    let unescaped = decode_html_entities(&no_tags);
    let trimmed = match unescaped.find(".mw-parser-output") {
        Some(pos) => &unescaped[..pos],
        None => &unescaped,
    };
    collapse_whitespace(trimmed)
}

fn decode_html_entities(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'&' {
            if let Some(semi_rel) = s[i..].find(';') {
                let semi = i + semi_rel;
                if semi - i <= 12 {
                    let ent = &s[i + 1..semi];
                    let decoded: Option<char> = match ent {
                        "amp" => Some('&'),
                        "lt" => Some('<'),
                        "gt" => Some('>'),
                        "quot" => Some('"'),
                        "apos" => Some('\''),
                        "nbsp" => Some(' '),
                        _ if ent.starts_with("#x") || ent.starts_with("#X") => {
                            u32::from_str_radix(&ent[2..], 16).ok().and_then(char::from_u32)
                        }
                        _ if ent.starts_with('#') => {
                            ent[1..].parse::<u32>().ok().and_then(char::from_u32)
                        }
                        _ => None,
                    };
                    if let Some(c) = decoded {
                        out.push(c);
                        i = semi + 1;
                        continue;
                    }
                }
            }
        }
        let ch = s[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn collapse_whitespace(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn shorten(s: &str, limit: usize) -> String {
    let clean = collapse_whitespace(s);
    if clean.chars().count() <= limit {
        return clean;
    }
    let prefix: String = clean.chars().take(limit).collect();
    let cut = match prefix.rfind(' ') {
        Some(pos) if pos > 0 => prefix[..pos].trim_end_matches([',', ';', ':']),
        _ => prefix.as_str(),
    };
    let base = if cut.is_empty() { prefix.as_str() } else { cut };
    format!("{base}…")
}

fn strip_leading_parens(s: &str) -> &str {
    let t = s.trim_start();
    if let Some(rest) = t.strip_prefix('(') {
        if let Some(close) = rest.find(')') {
            return rest[close + 1..].trim_start();
        }
    }
    t
}

fn strip_french_elision(w: &str) -> &str {
    for p in ["qu'", "j'", "c'", "l'", "d'", "n'", "s'", "t'", "m'"] {
        if let Some(rest) = w.strip_prefix(p) {
            return rest;
        }
    }
    w
}

/// Fetch a strictly allowlisted `https://` resource with manual (re-validated) redirects, a strict
/// timeout (via `agent`) and a hard `max_bytes` body cap. Returns `Err(status)` on HTTP failure.
fn safe_fetch_text(agent: &ureq::Agent, url: &str, accept: &str, max_bytes: usize) -> Result<String, u16> {
    let mut cur_url = url.to_string();
    for _hop in 0..=3 {
        if !is_allowed_https_url(&cur_url) {
            return Err(0);
        }
        let resp = match agent
            .get(&cur_url)
            .set("User-Agent", USER_AGENT)
            .set("Accept", accept)
            .set("Accept-Language", "en-US,en;q=0.8")
            .call()
        {
            Ok(r) => r,
            Err(ureq::Error::Status(code, _)) => return Err(code),
            Err(_) => return Err(0),
        };
        let status = resp.status();
        if (300..400).contains(&status) {
            let loc = resp.header("location").ok_or(status)?;
            cur_url = if loc.starts_with("//") {
                format!("https:{loc}")
            } else if loc.starts_with('/') {
                let rest = cur_url.strip_prefix("https://").unwrap_or("");
                let host = rest.split('/').next().unwrap_or("");
                format!("https://{host}{loc}")
            } else {
                loc.to_string()
            };
            continue;
        }
        if !(200..300).contains(&status) || status == 202 {
            // 202 = DuckDuckGo anomaly / bot-check interstitial: treat as unavailable (never bypass).
            return Err(status);
        }
        let mut reader = resp.into_reader().take(max_bytes as u64);
        let mut buf = Vec::with_capacity(8192);
        if reader.read_to_end(&mut buf).is_err() {
            return Err(0);
        }
        return Ok(String::from_utf8_lossy(&buf).into_owned());
    }
    Err(0)
}

fn safe_fetch_json(agent: &ureq::Agent, url: &str) -> Option<Value> {
    let text = safe_fetch_text(agent, url, "application/json", MAX_WEB_BYTES).ok()?;
    let parsed: Value = serde_json::from_str(&text).ok()?;
    if parsed.is_object() {
        Some(parsed)
    } else {
        None
    }
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'%' if i + 2 < bytes.len() => {
                let hex = std::str::from_utf8(&bytes[i + 1..i + 3]).ok();
                if let Some(b) = hex.and_then(|h| u8::from_str_radix(h, 16).ok()) {
                    out.push(b);
                    i += 3;
                    continue;
                }
                out.push(b'%');
            }
            b'+' => out.push(b' '),
            b => out.push(b),
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

// ---------------------------------------------------------------------------
// Web RAG: snippet parsers, context-aware relevance scorer & gloss synthesizer

/// One retrieved evidence snippet from a web source.
#[derive(Clone, Debug, PartialEq)]
pub struct RagSnippet {
    /// Short source tag: `Search`, `Reddit`, `UrbanDict`, `Wiktionary`.
    pub source: &'static str,
    pub title: String,
    pub text: String,
    pub url: String,
    /// Community votes (UrbanDict thumbs delta / Reddit score), `0` when unknown.
    pub votes: i64,
}

const SPAM_MARKERS: &[&str] = &[
    "casino", "porn", "xxx", "nsfw", "onlyfans", "escort", "viagra", "crypto giveaway", "bet now",
    "free download", "download now", "buy now", "discount", "coupon", "promo code", "lyrics",
    "song by", "official video", "album", "subscribe", "sign up", "log in", "login", "cookies",
    "privacy policy", "javascript", "click here", "shop", "sale", "price",
];

const EXPLANATION_CUES: &[&str] = &[
    "slang", "means", "meaning", "refers to", "short for", "used to", "expression", "term for",
    "word for", "definition", "translates", "stands for", "synonym", "lingo", "colloquial",
];

fn lang_cues(lang: &str) -> &'static [&'static str] {
    match canonical_slang_lang(lang) {
        "Tagalog" => &["tagalog", "filipino", "pinoy", "pinay", "philippine", "taglish", "bisaya", "gay lingo"],
        "Spanish" => &["spanish", "mexican", "mexico", "latino", "argentin", "chilean", "colombian", "spain"],
        "French" => &["french", "france", "verlan", "argot", "quebec"],
        "Indonesian" | "Malay" => &["indonesia", "malay", "bahasa", "jakarta", "alay"],
        "Thai" => &["thai", "thailand"],
        "Japanese" => &["japanese", "japan", "nihongo"],
        "Korean" => &["korean", "korea", "k-pop", "kpop"],
        "Chinese" => &["chinese", "mandarin", "china", "weibo"],
        "Cantonese" => &["cantonese", "hong kong"],
        "Hindi" => &["hindi", "india", "desi", "bollywood"],
        "English" => &["internet", "gen z", "gen-z", "tiktok", "gaming", "gamer", "twitch", "meme", "twitter", "reddit"],
        _ => &[],
    }
}

fn normalize_term_key(s: &str) -> String {
    s.to_lowercase()
        .chars()
        .filter(|c| c.is_alphanumeric())
        .collect()
}

/// Extract an attribute value (e.g. `href`) from the opening tag at the start of `tag`.
fn tag_attr<'a>(tag: &'a str, attr: &str) -> Option<&'a str> {
    let open_end = tag.find('>')?;
    let open = &tag[..open_end];
    let pat = format!("{attr}=\"");
    let s = open.find(&pat)? + pat.len();
    let e = open[s..].find('"')? + s;
    Some(&open[s..e])
}

/// Inner text of the element whose opening tag begins at `chunk` start, up to the earliest
/// matching closing tag in `closes` (UTF-8 char-boundary safe even when truncated).
fn element_text_any(chunk: &str, closes: &[&str]) -> String {
    let Some(gt) = chunk.find('>') else {
        return String::new();
    };
    let body = &chunk[gt + 1..];
    let mut end = closes
        .iter()
        .filter_map(|c| body.find(c))
        .min()
        .unwrap_or_else(|| body.len().min(1200));
    while end > 0 && !body.is_char_boundary(end) {
        end -= 1;
    }
    clean_html(&body[..end])
}

/// Resolve DuckDuckGo `//duckduckgo.com/l/?uddg=<encoded>` redirect links to the real URL.
fn ddg_real_url(href: &str) -> String {
    let href = decode_html_entities(href);
    if let Some(pos) = href.find("uddg=") {
        let enc = &href[pos + 5..];
        let enc = enc.split('&').next().unwrap_or(enc);
        return percent_decode(enc);
    }
    href
}

/// Parse DuckDuckGo HTML search results (`html.duckduckgo.com/html/`) into snippets, skipping ads.
pub fn parse_ddg_html(html: &str) -> Vec<RagSnippet> {
    let mut out = Vec::new();
    for chunk in html.split("class=\"result__a\"").skip(1) {
        // An ad block carries `result--ad` / `badge--ad` markers before the next result.
        let head = &chunk[..chunk.len().min(chunk.find("result__snippet").unwrap_or(chunk.len()))];
        if head.contains("badge--ad") || head.contains("y.js?ad_") {
            continue;
        }
        let title = element_text_any(chunk, &["</a>"]);
        let url = tag_attr(chunk, "href").map(ddg_real_url).unwrap_or_default();
        let snippet = chunk
            .find("class=\"result__snippet\"")
            .map(|p| element_text_any(&chunk[p..], &["</a>", "</div>", "</p>", "</span>"]))
            .unwrap_or_default();
        if url.contains("duckduckgo.com/y.js") {
            continue;
        }
        if snippet.chars().count() >= 12 || title.chars().count() >= 12 {
            out.push(RagSnippet {
                source: "Search",
                title: shorten(&title, 140),
                text: shorten(&snippet, 420),
                url,
                votes: 0,
            });
        }
        if out.len() >= 8 {
            break;
        }
    }
    out
}

/// Parse Reddit public `search.json` listings into snippets (skips NSFW posts).
pub fn parse_reddit_json(v: &Value) -> Vec<RagSnippet> {
    let Some(children) = v
        .get("data")
        .and_then(|d| d.get("children"))
        .and_then(|c| c.as_array())
    else {
        return Vec::new();
    };
    children
        .iter()
        .filter_map(|c| c.get("data"))
        .filter(|d| !d.get("over_18").and_then(|b| b.as_bool()).unwrap_or(false))
        .filter_map(|d| {
            let title = collapse_whitespace(d.get("title").and_then(|t| t.as_str()).unwrap_or(""));
            let body = d.get("selftext").and_then(|t| t.as_str()).unwrap_or("");
            let body = shorten(&decode_html_entities(body), 420);
            if title.is_empty() && body.is_empty() {
                return None;
            }
            let sub = d.get("subreddit").and_then(|t| t.as_str()).unwrap_or("");
            let permalink = d.get("permalink").and_then(|t| t.as_str()).unwrap_or("");
            Some(RagSnippet {
                source: "Reddit",
                title: if sub.is_empty() { title } else { format!("{title} (r/{sub})") },
                text: body,
                url: format!("https://www.reddit.com{permalink}"),
                votes: d.get("score").and_then(|s| s.as_i64()).unwrap_or(0),
            })
        })
        .take(6)
        .collect()
}

/// Parse Urban Dictionary `define` JSON, keeping entries whose headword matches `term`
/// exactly OR contains `term` as an exact whole word (so `"Forda ferson"` matches `"forda"`,
/// while fuzzy mismatches like `"Slimber"` for `"slimbar"` are strictly rejected).
pub fn parse_urban_json(v: &Value, term: &str) -> Vec<RagSnippet> {
    let want = normalize_term_key(term);
    let Some(list) = v.get("list").and_then(|l| l.as_array()) else {
        return Vec::new();
    };
    list.iter()
        .filter(|e| {
            e.get("word").and_then(|w| w.as_str()).is_some_and(|w| {
                normalize_term_key(w) == want
                    || w.split(|c: char| !c.is_alphanumeric())
                        .any(|tok| !tok.is_empty() && normalize_term_key(tok) == want)
            })
        })
        .filter_map(|e| {
            let strip = |s: &str| -> String {
                collapse_whitespace(
                    &s.chars()
                        .map(|c| if matches!(c, '[' | ']' | '\r' | '\n') { ' ' } else { c })
                        .collect::<String>(),
                )
            };
            let def = strip(e.get("definition").and_then(|d| d.as_str()).unwrap_or(""));
            if def.is_empty() {
                return None;
            }
            let example = strip(e.get("example").and_then(|d| d.as_str()).unwrap_or(""));
            let up = e.get("thumbs_up").and_then(|x| x.as_i64()).unwrap_or(0);
            let dn = e.get("thumbs_down").and_then(|x| x.as_i64()).unwrap_or(0);
            Some(RagSnippet {
                source: "UrbanDict",
                title: shorten(&example, 160),
                text: shorten(&def, 420),
                url: String::new(),
                votes: up - dn,
            })
        })
        .take(5)
        .collect()
}

/// Context-aware relevance score of `snip` as an explanation of slang `term` in `lang`, spoken
/// within `context` (source utterance + draft translation). `>= RAG_MIN_SCORE` is accepted.
pub fn score_snippet(term: &str, lang: &str, context: &str, snip: &RagSnippet) -> f32 {
    if snip.text.chars().count() < 12 && snip.title.chars().count() < 12 {
        return -10.0;
    }
    let hay = format!("{} {}", snip.title, snip.text).to_lowercase();
    let t = term.to_lowercase();
    let mut s = 0.0f32;

    // 1. Term presence (UrbanDict definitions are already keyed to the exact headword).
    if find_span(&hay, &t, true).is_some() {
        s += 2.0;
    } else if snip.source != "UrbanDict" && snip.source != "Wiktionary" {
        s -= 3.0;
    }

    // 2. Explanation cues (capped).
    let cues = EXPLANATION_CUES.iter().filter(|c| hay.contains(*c)).count();
    s += (cues as f32).min(3.0);

    // 3. Language / community cues.
    let canon = canonical_slang_lang(lang);
    let lc = lang_cues(lang).iter().filter(|c| hay.contains(*c)).count();
    s += (lc as f32 * 1.5).min(3.0);
    if canon != "English" && lc == 0 && snip.source == "UrbanDict" {
        // Penalize untagged downvoted UrbanDict entries, but keep positively-voted slang entries
        // (e.g. Filipino slang whose UrbanDict definition omits the word "Filipino").
        if snip.votes < 0 {
            s -= 2.5;
        } else if snip.votes < 5 {
            s -= 0.8;
        }
    }

    // 4. Context overlap with the spoken sentence (content words only).
    let mut overlap = 0.0f32;
    for w in context
        .to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.chars().count() >= 4 && *w != t && !is_ordinary_word(w))
        .collect::<HashSet<_>>()
    {
        if find_span(&hay, w, true).is_some() {
            overlap += 0.6;
        }
    }
    s += overlap.min(1.8);

    // 5. Community votes.
    if snip.votes > 0 {
        s += ((snip.votes as f32 + 1.0).log10() * 0.5).min(1.0);
    } else if snip.votes < 0 {
        s -= 1.0;
    }

    // 6. Spam / unrelated penalties.
    let spam = SPAM_MARKERS.iter().filter(|m| hay.contains(*m)).count();
    s -= spam as f32 * 4.0;
    s
}

const GLOSS_CUES: &[&str] = &[
    "is slang for", "slang for", "short for", "stands for", "which means", "that means",
    "translates to", "means", "meaning", "term for", "word for", "refers to", "synonym for",
    "used to say", "used to express", "used to describe",
];

fn finalize_gloss(raw: &str) -> String {
    let mut g = raw.trim().trim_end_matches(['\'', ':', '-', ' ']).trim();
    for p in ["a ", "an ", "the ", "to be "] {
        if let Some(rest) = g.strip_prefix(p) {
            g = rest.trim_start();
        }
    }
    for stop in [" in tagalog", " in filipino", " in english", " in spanish", " and is", " which is"] {
        if let Some(p) = g.find(stop) {
            return g[..p].trim().to_string();
        }
    }
    g.to_string()
}

fn tidy_gloss(raw: &str) -> String {
    let mut g = raw.trim_start_matches([':', '-', '—', '=', ' ', ',']);
    loop {
        let before = g;
        for p in ["is ", "are ", "a ", "an ", "the ", "literally ", "basically ", "simply ", "something like ", "to be "] {
            if let Some(rest) = g.strip_prefix(p) {
                g = rest.trim_start_matches([' ', ':', ',']);
            }
        }
        if g == before {
            break;
        }
    }
    if let Some(first) = g.chars().next() {
        let close = match first {
            '"' => Some('"'),
            '\'' => Some('\''),
            '“' => Some('”'),
            '‘' => Some('’'),
            _ => None,
        };
        if let Some(cq) = close {
            let inner = &g[first.len_utf8()..];
            if let Some(end) = inner.find(cq) {
                return finalize_gloss(&inner[..end]);
            }
            g = inner;
        }
    }
    let cut = g
        .find(['.', ';', '(', '!', '?', '\n', '"', '”', '“', ',', '|'])
        .unwrap_or(g.len());
    finalize_gloss(&g[..cut])
}

/// Distill a crisp `<= 6` word English gloss for `term` from an explanation snippet.
pub fn distill_gloss(term: &str, text: &str, definition_style: bool) -> Option<String> {
    let low = text.to_lowercase();
    let t = term.to_lowercase();
    let after_term = find_span(&low, &t, true).map(|(_, e)| e).unwrap_or(0);
    let window_end = low.len().min(after_term + 220);
    let mut window_end_fixed = window_end;
    while !low.is_char_boundary(window_end_fixed) {
        window_end_fixed -= 1;
    }
    let window = &low[after_term..window_end_fixed];

    let mut cand: Option<String> = None;
    let mut best_pos = usize::MAX;
    for cue in GLOSS_CUES {
        if let Some(p) = window.find(cue) {
            if p < best_pos {
                best_pos = p;
                cand = Some(tidy_gloss(&window[p + cue.len()..]));
            }
        }
    }
    if cand.as_ref().map_or(true, |c| c.is_empty()) && definition_style {
        cand = Some(tidy_gloss(strip_leading_parens(&low)));
    }
    let g = cand?;
    let g_norm = normalize_term_key(&g);
    if g_norm.is_empty()
        || g_norm == normalize_term_key(&t)
        || !is_clean_rag_gloss(&g)
        || SPAM_MARKERS.iter().any(|m| g.contains(m))
    {
        return None;
    }
    Some(g)
}

/// Best sentence of `text` mentioning `term` (falls back to the whole text), shortened for tooltips.
fn meaning_sentence(term: &str, text: &str) -> String {
    let t = term.to_lowercase();
    let best = text
        .split_inclusive(['.', '!', '?'])
        .find(|s| find_span(&s.to_lowercase(), &t, true).is_some())
        .unwrap_or(text);
    shorten(best.trim(), 125)
}

/// RAG synthesizer: score every snippet, distill a gloss, and return the best validated note
/// (tagged `web RAG (<Source>)`) with its score, or `None` if nothing clears `RAG_MIN_SCORE`.
pub fn synthesize_rag_note(
    term: &str,
    lang: &str,
    context: &str,
    snippets: &[RagSnippet],
) -> Option<(SlangNote, f32)> {
    let mut scored: Vec<(f32, &RagSnippet, Option<String>)> = snippets
        .iter()
        .map(|sn| {
            let def_style = matches!(sn.source, "UrbanDict" | "Wiktionary");
            let gloss = distill_gloss(term, &sn.text, def_style)
                .or_else(|| distill_gloss(term, &sn.title, false));
            (score_snippet(term, lang, context, sn), sn, gloss)
        })
        .collect();
    // Agreement bonus: independent snippets distilling the same gloss reinforce each other.
    let glosses: Vec<String> = scored.iter().filter_map(|(_, _, g)| g.clone()).collect();
    for (s, _, g) in scored.iter_mut() {
        if let Some(g) = g {
            let agree = glosses.iter().filter(|o| *o == g).count().saturating_sub(1);
            *s += 0.5 + (agree as f32).min(2.0);
        }
    }
    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let (score, sn, gloss) = scored.into_iter().next()?;
    if score < RAG_MIN_SCORE {
        return None;
    }
    let base_text = if sn.text.chars().count() >= 12 { &sn.text } else { &sn.title };
    let meaning = meaning_sentence(term, base_text);
    Some((
        SlangNote {
            term: term.to_string(),
            literal: gloss.unwrap_or_default(),
            meaning,
            lang: lang.to_string(),
            source: format!("web RAG ({})", sn.source),
        },
        score,
    ))
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(untagged)]
enum CacheEntry {
    Hit {
        term: String,
        #[serde(default, alias = "literal")]
        gloss: String,
        meaning: String,
        #[serde(default)]
        source: String,
    },
    Miss {
        miss_at: u64,
    },
}

type WebJob = Box<dyn FnOnce() + Send + 'static>;

/// Fast 0 ms curated multilingual slang matcher + schema-v4 durable disk cache + non-blocking
/// bounded 2-worker `ureq` HTTPS Web-RAG slang resolver.
pub struct SlangResolver {
    cache_path: PathBuf,
    cache: Arc<Mutex<HashMap<String, CacheEntry>>>,
    sorted_builtin: HashMap<&'static str, Vec<BuiltinEntry>>,
    known_words: HashSet<String>,
    agent: ureq::Agent,
    web_lookup_enabled: Arc<AtomicBool>,
    pending_jobs: Arc<AtomicUsize>,
    ddg_backoff_until: AtomicU64,
    reddit_backoff_until: AtomicU64,
    job_tx: Mutex<Option<mpsc::Sender<WebJob>>>,
    workers: Mutex<Vec<JoinHandle<()>>>,
}

impl SlangResolver {
    /// Construct a `SlangResolver` backed by `cache_path` (or default `%APPDATA%\Voice\slang_cache.json`).
    pub fn new(cache_path: Option<PathBuf>) -> Self {
        let path = cache_path.unwrap_or_else(default_slang_cache_path);
        let cache = Arc::new(Mutex::new(Self::load_cache_from_disk(&path)));

        let mut sorted_builtin = HashMap::new();
        let mut known_words = HashSet::new();
        for &lang in &[
            "Thai",
            "French",
            "Japanese",
            "Korean",
            "Spanish",
            "Chinese",
            "Cantonese",
            "Indonesian",
            "Tagalog",
            "Hindi",
            "English",
        ] {
            if let Some(entries) = builtin_for_lang(lang) {
                for &(term, _, _) in entries {
                    for w in term.to_lowercase().split_whitespace() {
                        if !w.is_empty() {
                            known_words.insert(w.to_string());
                        }
                    }
                }
                let mut v = entries.to_vec();
                v.sort_by(|a, b| b.0.chars().count().cmp(&a.0.chars().count()));
                sorted_builtin.insert(lang, v);
            }
        }

        let agent = ureq::AgentBuilder::new()
            .timeout_connect(Duration::from_millis(1200))
            .timeout(Duration::from_millis(WEB_HTTP_TIMEOUT_MS))
            .redirects(0)
            .build();

        let pending_jobs = Arc::new(AtomicUsize::new(0));
        let (tx, rx) = mpsc::channel::<WebJob>();
        let shared_rx = Arc::new(Mutex::new(rx));
        let mut workers = Vec::with_capacity(2);
        for idx in 0..2 {
            let rx_c = Arc::clone(&shared_rx);
            let pending_c = Arc::clone(&pending_jobs);
            if let Ok(h) = thread::Builder::new()
                .name(format!("slang-web-{idx}"))
                .spawn(move || loop {
                    let job = {
                        let Ok(guard) = rx_c.lock() else { break };
                        guard.recv()
                    };
                    match job {
                        Ok(f) => {
                            struct PendingGuard<'a>(&'a AtomicUsize);
                            impl Drop for PendingGuard<'_> {
                                fn drop(&mut self) {
                                    self.0.fetch_sub(1, Ordering::Relaxed);
                                }
                            }
                            let _guard = PendingGuard(&pending_c);
                            f();
                        }
                        Err(_) => break,
                    }
                })
            {
                workers.push(h);
            }
        }

        Self {
            cache_path: path,
            cache,
            sorted_builtin,
            known_words,
            agent,
            web_lookup_enabled: Arc::new(AtomicBool::new(true)),
            pending_jobs,
            ddg_backoff_until: AtomicU64::new(0),
            reddit_backoff_until: AtomicU64::new(0),
            job_tx: Mutex::new(Some(tx)),
            workers: Mutex::new(workers),
        }
    }

    /// Enable or disable live HTTPS lookups (useful for deterministic offline tests).
    pub fn set_web_lookup_enabled(&self, enabled: bool) {
        self.web_lookup_enabled.store(enabled, Ordering::Relaxed);
    }

    pub fn cache_path(&self) -> &Path {
        &self.cache_path
    }

    fn load_cache_from_disk(path: &Path) -> HashMap<String, CacheEntry> {
        let mut map = HashMap::new();
        if !path.is_file() {
            return map;
        }
        let Ok(raw) = fs::read_to_string(path) else {
            return map;
        };
        let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(&raw) else {
            return map;
        };
        let ver = obj
            .get("__schema_version__")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        if ver != SLANG_CACHE_SCHEMA_VERSION as u64 {
            // Schema v3 purges noisy legacy web-cached dictionary words!
            let _ = Self::save_cache_to_disk(path, &map);
            return map;
        }
        for (k, v) in obj {
            if k == "__schema_version__" || v.is_null() {
                continue;
            }
            if let Ok(entry) = serde_json::from_value::<CacheEntry>(v) {
                map.insert(k, entry);
            }
        }
        map
    }

    fn save_cache_to_disk(path: &Path, map: &HashMap<String, CacheEntry>) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut obj = Map::new();
        obj.insert(
            "__schema_version__".to_string(),
            Value::from(SLANG_CACHE_SCHEMA_VERSION),
        );
        for (k, v) in map {
            if let Ok(val) = serde_json::to_value(v) {
                obj.insert(k.clone(), val);
            }
        }
        let bytes = serde_json::to_string_pretty(&Value::Object(obj))
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        let fname = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("slang_cache.json");
        let tmp = path.with_file_name(format!("{fname}.{}.tmp", std::process::id()));
        let write_res = (|| -> std::io::Result<()> {
            let mut file = fs::File::create(&tmp)?;
            file.write_all(bytes.as_bytes())?;
            file.sync_all()?;
            Ok(())
        })();
        if let Err(e) = write_res {
            let _ = fs::remove_file(&tmp);
            return Err(e);
        }
        if let Err(e) = fs::rename(&tmp, path) {
            let _ = fs::remove_file(&tmp);
            return Err(e);
        }
        Ok(())
    }

    /// Manually insert a web-cached entry (useful for persisting externally learned notes or tests).
    pub fn insert_cached_note(&self, lang: &str, note: &SlangNote) {
        let canon = canonical_slang_lang(lang);
        let key = format!("{canon}::{}", note.term.to_lowercase());
        let entry = CacheEntry::Hit {
            term: note.term.clone(),
            gloss: note.literal.clone(),
            meaning: note.meaning.clone(),
            source: if note.source.is_empty() {
                "web".to_string()
            } else {
                note.source.clone()
            },
        };
        let mut guard = self.cache.lock().unwrap();
        guard.insert(key, entry);
        let _ = Self::save_cache_to_disk(&self.cache_path, &guard);
    }

    /// Instant (`< 0.3 ms`) lookup against curated multilingual glossaries + persistent non-English
    /// web cache, with elongated-word normalization (`sobraaaang` -> `sobrang`, `sheeeesh` -> `sheesh`).
    /// Never auto-badges English dictionary words from web cache.
    pub fn match_builtin(&self, src_lang: &str, src_text: &str) -> Vec<SlangNote> {
        let mut hits: Vec<SlangNote> = Vec::new();
        let mut matched_spans: Vec<(usize, usize)> = Vec::new();
        let low = src_text.to_lowercase();
        let canon_src = canonical_slang_lang(src_lang);

        let snapshot: Vec<(String, CacheEntry)> = {
            let guard = self.cache.lock().unwrap();
            guard
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect()
        };
        let cached_words: HashSet<String> = snapshot
            .iter()
            .filter_map(|(k, v)| match v {
                CacheEntry::Hit { meaning, .. } if !meaning.is_empty() => {
                    let t = k.split_once("::").map_or(k.as_str(), |(_, t)| t);
                    Some(t.to_lowercase())
                }
                _ => None,
            })
            .collect();
        let is_known = |w: &str| self.known_words.contains(w) || cached_words.contains(w);
        let norm = normalize_text_for_match(&low, &is_known);

        for lang in langs_to_search(src_lang) {
            let Some(entries) = self.sorted_builtin.get(lang) else {
                continue;
            };
            let spaced = is_spaced_lang(lang);
            for &(term, gloss, meaning) in entries {
                let t_low = term.to_lowercase();
                let Some((s, e)) = find_span(&norm.text, &t_low, spaced) else {
                    continue;
                };
                if matched_spans.iter().any(|&(ms, me)| !(e <= ms || s >= me)) {
                    continue;
                }
                matched_spans.push((s, e));
                let actual_term = norm.original_slice(src_text, s, e);
                hits.push(SlangNote {
                    term: actual_term,
                    literal: gloss.to_string(),
                    meaning: meaning.to_string(),
                    lang: lang.to_string(),
                    source: "slang".to_string(),
                });
                if hits.len() >= 4 {
                    return hits;
                }
            }
        }

        // Also check previously web-learned NON-English terms in persistent schema-v4 cache.
        let is_spaced = is_spaced_lang(src_lang);
        for (key, entry) in snapshot {
            let CacheEntry::Hit {
                gloss,
                meaning,
                source,
                ..
            } = entry
            else {
                continue;
            };
            if meaning.is_empty() {
                continue;
            }
            let (k_lang, k_term) = match key.split_once("::") {
                Some((l, t)) => (l, t),
                None => ("", key.as_str()),
            };
            let k_canon = canonical_slang_lang(k_lang);
            if k_canon == "English" && !source.starts_with("web RAG") {
                continue; // Never auto-badge legacy English dictionary words; allow validated Web RAG slang!
            }
            if !k_canon.is_empty() && k_canon != canon_src {
                continue;
            }
            let k_low = k_term.to_lowercase();
            if is_ordinary_word(&k_low) {
                continue;
            }
            let Some((s, e)) = find_span(&norm.text, &k_low, is_spaced) else {
                continue;
            };
            if matched_spans.iter().any(|&(ms, me)| !(e <= ms || s >= me)) {
                continue;
            }
            if hits.iter().any(|h| {
                let hl = h.term.to_lowercase();
                hl.contains(&k_low) || k_low.contains(&hl)
            }) {
                continue;
            }
            matched_spans.push((s, e));
            let actual_term = norm.original_slice(src_text, s, e);
            let short_lit = if gloss.is_empty() {
                meaning.chars().take(48).collect()
            } else {
                gloss
            };
            hits.push(SlangNote {
                term: actual_term,
                literal: short_lit,
                meaning,
                lang: src_lang.to_string(),
                source: if source.is_empty() {
                    "web".to_string()
                } else {
                    source
                },
            });
            if hits.len() >= 4 {
                break;
            }
        }

        hits
    }

    /// Detect candidate unknown/new slang words from the **source utterance** without
    /// false-positiving ordinary English or textbook words. Always returns empty for
    /// `src_lang == "English"` (bogus-English-slang purge).
    pub fn find_unknown_candidates(
        &self,
        src_lang: &str,
        src_text: &str,
        tgt_text: &str,
        existing_terms: &HashSet<String>,
    ) -> Vec<String> {
        if src_lang.eq_ignore_ascii_case("english") {
            return Vec::new();
        }
        let mut cands: Vec<String> = Vec::new();
        let tgt_low = tgt_text.to_lowercase();

        let covered = |tok: &str| -> bool {
            existing_terms
                .iter()
                .any(|e| e == tok || e.split_whitespace().any(|part| part == tok))
        };

        // 1. Source-utterance words left untranslated verbatim in MT output (never ordinary English!)
        for raw_w in extract_latin_tokens(src_text) {
            let low = raw_w.to_lowercase();
            let wl = strip_french_elision(&low).trim_matches(['\'', '-']);
            let norm_w = normalize_elongated_word(wl, &|w| self.known_words.contains(w));
            if norm_w.chars().count() < 3
                || is_ordinary_word(&norm_w)
                || covered(wl)
                || covered(&norm_w)
            {
                continue;
            }
            if (find_span(&tgt_low, wl, true).is_some()
                || find_span(&tgt_low, &norm_w, true).is_some())
                && !cands.iter().any(|c| c == &norm_w)
            {
                cands.push(norm_w);
                if cands.len() >= 4 {
                    return cands;
                }
            }
        }

        // 2. For Thai / Japanese / Korean / Chinese / Cantonese, check non-ASCII tokens left in English output
        if matches!(
            src_lang,
            "Thai" | "Japanese" | "Korean" | "Chinese" | "Cantonese"
        ) {
            for tok in extract_cjk_thai_tokens(tgt_text) {
                let tl = tok.to_lowercase();
                if !existing_terms.contains(&tl) && !cands.contains(&tok) {
                    cands.push(tok);
                    if cands.len() >= 4 {
                        break;
                    }
                }
            }
        }

        cands.truncate(4);
        cands
    }

    /// Extract up to 3 significant (non-ordinary) terms from `src_text` for on-demand `'?'` lookup.
    pub fn extract_force_lookup_terms(src_text: &str, existing_notes: &[SlangNote]) -> Vec<String> {
        let existing: HashSet<String> = existing_notes
            .iter()
            .map(|n| n.term.to_lowercase())
            .collect();
        let mut out = Vec::new();
        for tok in extract_latin_tokens(src_text)
            .into_iter()
            .chain(extract_cjk_thai_tokens(src_text))
        {
            let clean = tok.to_lowercase().trim_matches(['\'', '-']).to_string();
            if !clean.is_empty()
                && !is_ordinary_word(&clean)
                && !existing.contains(&clean)
                && !out.contains(&clean)
            {
                out.push(clean);
                if out.len() >= 3 {
                    break;
                }
            }
        }
        out
    }

    // -----------------------------------------------------------------------
    // Multi-Source Live Public HTTPS JSON API Lookups (no API keys!)

    fn classify_wiktionary_slang_batch(&self, terms: &[String]) -> HashMap<String, &'static str> {
        let mut result = HashMap::new();
        if terms.is_empty() {
            return result;
        }
        let joined = terms
            .iter()
            .take(6)
            .cloned()
            .collect::<Vec<_>>()
            .join("|");
        let url = format!(
            "https://en.wiktionary.org/w/api.php?action=query&prop=categories&cllimit=50&titles={}&format=json",
            percent_encode_uri(&joined)
        );
        let Some(data) = safe_fetch_json(&self.agent, &url) else {
            for t in terms {
                result.insert(t.to_lowercase(), "missing");
            }
            return result;
        };
        let Some(pages) = data
            .get("query")
            .and_then(|q| q.get("pages"))
            .and_then(|p| p.as_object())
        else {
            return result;
        };
        for page in pages.values() {
            let title = page
                .get("title")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_lowercase();
            if page.get("missing").is_some() {
                result.insert(title, "missing");
                continue;
            }
            let is_slang = page
                .get("categories")
                .and_then(|c| c.as_array())
                .is_some_and(|arr| {
                    arr.iter().any(|c| {
                        let ct = c
                            .get("title")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_lowercase();
                        WIKT_SLANG_CATS.iter().any(|k| ct.contains(k))
                    })
                });
            result.insert(title, if is_slang { "slang" } else { "plain" });
        }
        result
    }

    fn query_en_wiktionary(&self, term: &str, lang: &str, require_slang_tag: bool) -> Option<SlangNote> {
        let url = format!(
            "https://en.wiktionary.org/api/rest_v1/page/definition/{}",
            percent_encode_uri(term)
        );
        let data = safe_fetch_json(&self.agent, &url)?;
        let code = wikt_lang_code(lang).unwrap_or("");
        // Strictly match the target language section ONLY — never fall back to `data["other"]`,
        // which returns unrelated Latin/Old Norse inflections (e.g. "forda" -> "nominative/accusative plural")
        // and short-circuits DuckDuckGo/Reddit Web RAG!
        let sections = data
            .get(code)
            .and_then(|v| v.as_array())
            .filter(|a| !a.is_empty())?;

        let mut all_defs = Vec::new();
        for entry in sections {
            let Some(defs) = entry.get("definitions").and_then(|d| d.as_array()) else {
                continue;
            };
            for d in defs {
                let raw_html = d.get("definition").and_then(|v| v.as_str()).unwrap_or("");
                let txt = clean_html(raw_html);
                let txt_low = txt.to_lowercase();
                if txt.is_empty()
                    || [
                        "plural of ",
                        "inflection of ",
                        "inflected form of ",
                        "nominative",
                        "accusative",
                        "genitive",
                        "dative",
                        "vocative",
                        "alternative spelling of ",
                        "alternative form of ",
                        "synonym of ",
                        "contraction of ",
                        "clipping of ",
                        "ellipsis of ",
                        "short for ",
                    ]
                    .iter()
                    .any(|p| txt_low.starts_with(p))
                {
                    continue;
                }
                let raw_low = raw_html.to_lowercase();
                if WIKT_SLANG_CATS
                    .iter()
                    .any(|tag| raw_low.contains(tag) || txt_low.contains(tag))
                {
                    let short = strip_leading_parens(&txt)
                        .split(';')
                        .next()
                        .unwrap_or("")
                        .split('.')
                        .next()
                        .unwrap_or("")
                        .trim();
                    return Some(SlangNote {
                        term: term.to_string(),
                        literal: shorten(short, 42),
                        meaning: shorten(&txt, 125),
                        lang: lang.to_string(),
                        source: "web (Wiktionary)".to_string(),
                    });
                }
                all_defs.push(txt);
            }
        }

        if !require_slang_tag {
            if let Some(d) = all_defs.first() {
                let short = strip_leading_parens(d)
                    .split(';')
                    .next()
                    .unwrap_or("")
                    .split('.')
                    .next()
                    .unwrap_or("")
                    .trim();
                return Some(SlangNote {
                    term: term.to_string(),
                    literal: shorten(short, 42),
                    meaning: shorten(d, 125),
                    lang: lang.to_string(),
                    source: "web (Wiktionary)".to_string(),
                });
            }
        }
        None
    }

    fn query_native_wiktionary(&self, term: &str, lang: &str) -> Option<SlangNote> {
        let code = wikt_lang_code(lang)?;
        if !matches!(code, "fr" | "th" | "ja" | "ko" | "es" | "de" | "zh") {
            return None;
        }
        let url = format!(
            "https://{code}.wiktionary.org/w/api.php?action=query&prop=extracts&explaintext=1&exchars=700&titles={}&format=json",
            percent_encode_uri(term)
        );
        let data = safe_fetch_json(&self.agent, &url)?;
        let pages = data.get("query")?.get("pages")?.as_object()?;
        let page = pages.values().next()?;
        let extract = page.get("extract")?.as_str()?;
        for line in extract.lines() {
            let ln = line.trim();
            if ln.chars().count() < 8 || ln.starts_with('=') {
                continue;
            }
            let ln_low = ln.to_lowercase();
            if WIKT_SLANG_CATS.iter().any(|t| ln_low.contains(t)) {
                let meaning = shorten(ln, 140);
                let first = meaning.split('.').next().unwrap_or(&meaning);
                return Some(SlangNote {
                    term: term.to_string(),
                    literal: shorten(first, 42),
                    meaning,
                    lang: lang.to_string(),
                    source: format!("web ({code}.Wiktionary)"),
                });
            }
        }
        None
    }

    fn query_wikimedia_search_snippets(&self, host: &str, source: &'static str, query: &str) -> Vec<RagSnippet> {
        let url = format!(
            "https://{host}/w/api.php?action=query&list=search&srsearch={}&srlimit=4&utf8=1&format=json",
            percent_encode_uri(query)
        );
        let Some(data) = safe_fetch_json(&self.agent, &url) else {
            return Vec::new();
        };
        let Some(arr) = data
            .get("query")
            .and_then(|q| q.get("search"))
            .and_then(|s| s.as_array())
        else {
            return Vec::new();
        };
        arr.iter()
            .filter_map(|item| {
                let title = collapse_whitespace(item.get("title").and_then(|v| v.as_str()).unwrap_or(""));
                let snip = clean_html(item.get("snippet").and_then(|v| v.as_str()).unwrap_or(""));
                if snip.chars().count() < 12 {
                    return None;
                }
                Some(RagSnippet {
                    source,
                    title: shorten(&title, 120),
                    text: shorten(&snip, 420),
                    url: format!("https://{host}/wiki/{}", percent_encode_uri(&title.replace(' ', "_"))),
                    votes: 0,
                })
            })
            .collect()
    }

    fn query_urban_dictionary_snippets(&self, term: &str) -> Vec<RagSnippet> {
        let url = format!(
            "https://api.urbandictionary.com/v0/define?term={}",
            percent_encode_uri(term)
        );
        match safe_fetch_json(&self.agent, &url) {
            Some(data) => parse_urban_json(&data, term),
            None => Vec::new(),
        }
    }

    fn query_ddg_html_snippets(&self, term: &str, lang: &str) -> Vec<RagSnippet> {
        let now = now_unix_secs();
        if now < self.ddg_backoff_until.load(Ordering::Relaxed) {
            return Vec::new();
        }
        let canon = canonical_slang_lang(lang);
        let q = if canon != "English" {
            format!("{term} {lang} meaning")
        } else {
            format!("{term} slang meaning")
        };
        let url = format!(
            "https://html.duckduckgo.com/html/?q={}",
            percent_encode_uri(&q)
        );
        match safe_fetch_text(&self.agent, &url, "text/html,application/xhtml+xml", MAX_WEB_HTML_BYTES) {
            Ok(html) => parse_ddg_html(&html),
            Err(status) => {
                if matches!(status, 202 | 403 | 429) {
                    self.ddg_backoff_until
                        .store(now + SOURCE_BACKOFF_SECS, Ordering::Relaxed);
                }
                Vec::new()
            }
        }
    }

    fn query_reddit_json_snippets(&self, term: &str, lang: &str) -> Vec<RagSnippet> {
        let now = now_unix_secs();
        if now < self.reddit_backoff_until.load(Ordering::Relaxed) {
            return Vec::new();
        }
        let canon = canonical_slang_lang(lang);
        let q = if canon != "English" {
            format!("{term} {lang} meaning")
        } else {
            format!("{term} slang meaning")
        };
        let url = format!(
            "https://www.reddit.com/search.json?q={}&limit=4&sort=relevance",
            percent_encode_uri(&q)
        );
        match safe_fetch_text(&self.agent, &url, "application/json", MAX_WEB_BYTES) {
            Ok(raw) => serde_json::from_str::<Value>(&raw)
                .ok()
                .map(|v| parse_reddit_json(&v))
                .unwrap_or_default(),
            Err(status) => {
                if matches!(status, 403 | 429) {
                    self.reddit_backoff_until
                        .store(now + SOURCE_BACKOFF_SECS, Ordering::Relaxed);
                }
                Vec::new()
            }
        }
    }

    /// Synchronously query cached or live HTTPS multi-source Web-RAG for a single term.
    pub fn lookup_term_web(
        &self,
        term: &str,
        lang: &str,
        force: bool,
        wikt_class: Option<&str>,
    ) -> Option<SlangNote> {
        self.lookup_term_web_with_context(term, lang, "", force, wikt_class)
    }

    /// Synchronously query cached or live HTTPS multi-source Web-RAG with full utterance context
    /// for relevance scoring and gloss distillation.
    pub fn lookup_term_web_with_context(
        &self,
        term: &str,
        lang: &str,
        context: &str,
        force: bool,
        wikt_class: Option<&str>,
    ) -> Option<SlangNote> {
        let term_low = term.to_lowercase();
        if is_ordinary_word(&term_low) {
            return None;
        }
        let canon = canonical_slang_lang(lang);
        let key = format!("{canon}::{term_low}");
        let now_ts = now_unix_secs();
        {
            let guard = self.cache.lock().unwrap();
            if let Some(entry) = guard.get(&key) {
                match entry {
                    CacheEntry::Miss { miss_at } => {
                        if !force && now_ts.saturating_sub(*miss_at) < MISS_TTL_SECS {
                            return None;
                        }
                    }
                    CacheEntry::Hit {
                        term: ct,
                        gloss,
                        meaning,
                        source,
                    } if !meaning.is_empty() => {
                        return Some(SlangNote {
                            term: ct.clone(),
                            literal: gloss.clone(),
                            meaning: meaning.clone(),
                            lang: lang.to_string(),
                            source: source.clone(),
                        });
                    }
                    _ => {}
                }
            }
        }

        if !self.web_lookup_enabled.load(Ordering::Relaxed) {
            return None;
        }

        let w_class = match wikt_class {
            Some(c) => c,
            None if !force => self
                .classify_wiktionary_slang_batch(&[term.to_string()])
                .get(&term_low)
                .copied()
                .unwrap_or("missing"),
            None => "missing",
        };

        if !force && w_class == "plain" {
            let mut guard = self.cache.lock().unwrap();
            guard.insert(key, CacheEntry::Miss { miss_at: now_ts });
            return None;
        }

        let started = Instant::now();
        let deadline = Duration::from_millis(RAG_TERM_DEADLINE_MS);
        let mut res: Option<SlangNote> = None;

        // 1. Wiktionary (fast structured dictionary — tagged `web RAG (Wiktionary)`)
        if w_class == "slang" || force {
            if let Some(mut note) = self.query_en_wiktionary(term, lang, false) {
                note.source = "web RAG (Wiktionary)".to_string();
                res = Some(note);
            }
        }
        if res.is_none() && !canon.eq_ignore_ascii_case("english") && started.elapsed() < deadline {
            if let Some(note) = self.query_native_wiktionary(term, lang) {
                res = Some(note);
            }
        }

        // 2. Multi-Source Web-Search RAG: try zero-rate-limit open JSON APIs FIRST (UrbanDict +
        //    Wiktionary/Wikipedia search) and only hit DuckDuckGo/Reddit if still unresolved!
        if res.is_none() && (matches!(w_class, "slang" | "missing") || force) {
            let mut snippets: Vec<RagSnippet> = Vec::new();
            if started.elapsed() < deadline {
                snippets.extend(self.query_urban_dictionary_snippets(term));
            }
            if started.elapsed() < deadline {
                let wq = if canon != "English" {
                    format!("{term} {lang} slang")
                } else {
                    format!("{term} slang")
                };
                snippets.extend(self.query_wikimedia_search_snippets(
                    "en.wiktionary.org",
                    "Wiktionary",
                    &wq,
                ));
                snippets.extend(self.query_wikimedia_search_snippets(
                    "en.wikipedia.org",
                    "Wikipedia",
                    &wq,
                ));
            }
            if let Some((note, _score)) = synthesize_rag_note(term, lang, context, &snippets) {
                res = Some(note);
            } else {
                if started.elapsed() < deadline {
                    snippets.extend(self.query_ddg_html_snippets(term, lang));
                }
                if started.elapsed() < deadline {
                    snippets.extend(self.query_reddit_json_snippets(term, lang));
                }
                if let Some((note, _score)) = synthesize_rag_note(term, lang, context, &snippets) {
                    res = Some(note);
                }
            }
        }

        let mut guard = self.cache.lock().unwrap();
        if let Some(ref note) = res {
            guard.insert(
                key,
                CacheEntry::Hit {
                    term: note.term.clone(),
                    gloss: note.literal.clone(),
                    meaning: note.meaning.clone(),
                    source: note.source.clone(),
                },
            );
        } else {
            guard.insert(key, CacheEntry::Miss { miss_at: now_ts });
        }
        let _ = Self::save_cache_to_disk(&self.cache_path, &guard);
        res
    }

    /// Submit a non-blocking background web-RAG slang lookup. Invokes `on_found(utt_id, notes)` on
    /// a background worker thread if one or more unknown slang meanings are discovered.
    #[allow(clippy::too_many_arguments)]
    pub fn lookup_async<F>(
        self: &Arc<Self>,
        utt_id: u64,
        src_lang: &str,
        src_text: &str,
        tgt_text: &str,
        existing_notes: &[SlangNote],
        force_terms: Option<Vec<String>>,
        on_found: F,
    ) where
        F: FnOnce(u64, Vec<SlangNote>) + Send + 'static,
    {
        let existing_set: HashSet<String> = existing_notes
            .iter()
            .map(|n| n.term.to_lowercase())
            .collect();
        let is_force = force_terms.is_some();
        let raw_cands = match force_terms {
            Some(ft) => ft,
            None => self.find_unknown_candidates(src_lang, src_text, tgt_text, &existing_set),
        };
        let cands: Vec<String> = raw_cands
            .into_iter()
            .filter(|c| !is_ordinary_word(c) && !existing_set.contains(&c.to_lowercase()))
            .take(4)
            .collect();
        if cands.is_empty() {
            return;
        }
        if !is_force && self.pending_jobs.load(Ordering::Relaxed) >= MAX_PENDING_WEB_JOBS {
            return;
        }

        let resolver = Arc::clone(self);
        let lang_owned = src_lang.to_string();
        let context_owned = format!("{src_text} {tgt_text}");
        let job: WebJob = Box::new(move || {
            let canon = canonical_slang_lang(&lang_owned);
            let uncached: Vec<String> = {
                let guard = resolver.cache.lock().unwrap();
                cands
                    .iter()
                    .filter(|c| !guard.contains_key(&format!("{canon}::{}", c.to_lowercase())))
                    .cloned()
                    .collect()
            };
            let w_classes =
                if !uncached.is_empty() && !is_force && resolver.web_lookup_enabled.load(Ordering::Relaxed) {
                    resolver.classify_wiktionary_slang_batch(&uncached)
                } else {
                    HashMap::new()
                };
            let mut found = Vec::new();
            for term in &cands {
                let w_cls = w_classes.get(&term.to_lowercase()).copied();
                if let Some(mut note) = resolver.lookup_term_web_with_context(
                    term,
                    &lang_owned,
                    &context_owned,
                    is_force,
                    w_cls,
                ) {
                    note.lang = lang_owned.clone();
                    found.push(note);
                }
            }
            if !found.is_empty() {
                on_found(utt_id, found);
            }
        });

        if let Ok(guard) = self.job_tx.lock() {
            if let Some(tx) = guard.as_ref() {
                self.pending_jobs.fetch_add(1, Ordering::Relaxed);
                if tx.send(job).is_err() {
                    self.pending_jobs.fetch_sub(1, Ordering::Relaxed);
                }
            }
        }
    }

    /// Gracefully stop background web worker threads.
    pub fn shutdown(&self) {
        if let Ok(mut tx) = self.job_tx.lock() {
            tx.take();
        }
        if let Ok(mut workers) = self.workers.lock() {
            for h in workers.drain(..) {
                let _ = h.join();
            }
        }
    }
}

impl Drop for SlangResolver {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn is_latin_slang_tok_char(c: char) -> bool {
    c.is_ascii_alphabetic()
        || (('\u{00C0}'..='\u{00FF}').contains(&c) && c.is_alphabetic())
        || c == '\''
        || c == '-'
}

fn extract_latin_tokens(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut start: Option<usize> = None;
    let mut push_tok = |tok: &str| {
        let len = tok.chars().count();
        if (3..=22).contains(&len) {
            out.push(tok.to_string());
        }
    };
    for (idx, ch) in text.char_indices() {
        if is_latin_slang_tok_char(ch) {
            if start.is_none() {
                start = Some(idx);
            }
        } else if let Some(s) = start.take() {
            push_tok(&text[s..idx]);
        }
    }
    if let Some(s) = start {
        push_tok(&text[s..]);
    }
    out
}

fn extract_cjk_thai_tokens(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut kind = 0u8; // 1 = Thai, 2 = CJK/Kana/Hangul
    let flush = |cur: &mut String, kind: u8, out: &mut Vec<String>| {
        let n = cur.chars().count();
        if (kind == 1 && (2..=14).contains(&n)) || (kind == 2 && (2..=10).contains(&n)) {
            out.push(cur.clone());
        }
        cur.clear();
    };
    for ch in text.chars() {
        let o = ch as u32;
        let k = if (0x0E00..=0x0E7F).contains(&o) {
            1
        } else if (0x3040..=0x9FFF).contains(&o) || (0xAC00..=0xD7AF).contains(&o) {
            2
        } else {
            0
        };
        if k == 0 {
            flush(&mut cur, kind, &mut out);
            kind = 0;
        } else if k == kind {
            cur.push(ch);
        } else {
            flush(&mut cur, kind, &mut out);
            kind = k;
            cur.push(ch);
        }
    }
    flush(&mut cur, kind, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_cache_path(tag: &str) -> PathBuf {
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        std::env::temp_dir()
            .join(format!("voice_runtime_slang_{tag}_{}_{ts}.json", std::process::id()))
    }

    #[test]
    fn multilingual_slang_hits_longest_first_and_glossary_extraction() {
        let path = temp_cache_path("multi");
        let resolver = SlangResolver::new(Some(path.clone()));
        resolver.set_web_lookup_enabled(false);

        // Thai longest-first: "ปังมากแม่" must win over shorter "ปังมาก" / "ปัง"
        let th = resolver.match_builtin("Thai", "วันนี้ปังมากแม่ แต่เพื่อนช็อตฟีลสุด");
        assert!(th.iter().any(|n| n.term == "ปังมากแม่" && n.source == "slang"));
        assert!(th.iter().any(|n| n.term == "ช็อตฟีล" && n.literal == "killed the vibe"));
        let gl = extract_mt_glossary(&th, "Thai");
        assert!(gl.iter().any(|(k, v)| k == "ปังมากแม่" && v == "totally slaying"));

        // Cantonese + Chinese + Japanese + Korean + Spanish + Indonesian + Tagalog + Hindi + French
        let yue = resolver.match_builtin("Cantonese", "你搞乜鬼啊真係屈機");
        assert!(yue.iter().any(|n| n.term == "搞乜鬼"));
        assert!(yue.iter().any(|n| n.term == "屈機"));

        let zh = resolver.match_builtin("Chinese", "这波操作绝绝子，对面直接破防了");
        assert!(zh.iter().any(|n| n.term == "绝绝子"));
        assert!(zh.iter().any(|n| n.term == "破防"));

        let ja = resolver.match_builtin("Japanese", "マジやばい草生える");
        assert!(ja.iter().any(|n| n.term == "マジやばい"));
        assert!(ja.iter().any(|n| n.term == "草生える"));

        let ko = resolver.match_builtin("Korean", "오늘 완전 꿀잼 대박이네");
        assert!(ko.iter().any(|n| n.term == "꿀잼"));
        assert!(ko.iter().any(|n| n.term == "대박"));

        let es = resolver.match_builtin("Spanish", "No mames wey, qué onda");
        assert!(es.iter().any(|n| n.term.eq_ignore_ascii_case("no mames")));
        assert!(es.iter().any(|n| n.term.eq_ignore_ascii_case("wey")));

        let id = resolver.match_builtin("Indonesian", "Parah banget bro, aku lagi mager");
        assert!(id.iter().any(|n| n.term.eq_ignore_ascii_case("parah banget")));
        assert!(id.iter().any(|n| n.term.eq_ignore_ascii_case("mager")));

        let tl = resolver.match_builtin("Tagalog", "Wait lang pre, sana all petmalu");
        assert!(tl.iter().any(|n| n.term.eq_ignore_ascii_case("wait lang")));
        assert!(tl.iter().any(|n| n.term.eq_ignore_ascii_case("sana all")));

        let hi = resolver.match_builtin("Hindi", "भाई एकदम कड़क खेल, फोड़ दिया आज");
        assert!(hi.iter().any(|n| n.term == "एकदम कड़क"));
        assert!(hi.iter().any(|n| n.term == "फोड़ दिया"));

        let fr = resolver.match_builtin("French", "Wesh frérot, j'ai le seum c'est claqué au sol");
        assert!(fr.iter().any(|n| n.term.eq_ignore_ascii_case("claqué au sol")));
        assert!(fr.iter().any(|n| n.term.eq_ignore_ascii_case("j'ai le seum")));

        let _ = fs::remove_file(path);
    }

    #[test]
    fn english_bogus_slang_purge_and_tooltip_only_web_isolation() {
        let path = temp_cache_path("en_purge");
        let resolver = SlangResolver::new(Some(path.clone()));
        resolver.set_web_lookup_enabled(false);

        // Ordinary English words MUST yield zero hits and zero unknown web candidates
        let ordinary = "Hold on four seconds, check the speaker bridge near the doorway.";
        assert!(resolver.match_builtin("English", ordinary).is_empty());
        let cands = resolver.find_unknown_candidates("English", ordinary, ordinary, &HashSet::new());
        assert!(cands.is_empty(), "English auto-scan must NEVER produce bogus web candidates");

        // Real curated English slang hits cleanly, yet never creates HY-MT1.5 glossary entries
        let real_en = resolver.match_builtin("English", "No cap, he is totally cracked and lowkey goated");
        assert_eq!(real_en.len(), 4);
        assert!(extract_mt_glossary(&real_en, "English").is_empty());

        // Even if an English web entry somehow got into disk cache, match_builtin MUST ignore it
        resolver.insert_cached_note(
            "English",
            &SlangNote {
                term: "bridge".into(),
                literal: "bogus".into(),
                meaning: "bogus dictionary word".into(),
                lang: "English".into(),
                source: "web (Wiktionary)".into(),
            },
        );
        assert!(resolver.match_builtin("English", "cross the bridge now").is_empty());

        // Web-learned foreign slang appears as tooltip ONLY — NEVER enters HY-MT1.5 glossary!
        resolver.insert_cached_note(
            "French",
            &SlangNote {
                term: "quichon".into(),
                literal: "clown".into(),
                meaning: "Playful slang for someone acting silly".into(),
                lang: "French".into(),
                source: "web (UrbanDict)".into(),
            },
        );
        let fr_hits = resolver.match_builtin("French", "Quel quichon ce mec");
        assert_eq!(fr_hits.len(), 1);
        assert_eq!(fr_hits[0].source, "web (UrbanDict)");
        assert!(
            extract_mt_glossary(&fr_hits, "French").is_empty(),
            "web slang must NEVER poison HY-MT1.5 terminology glossary"
        );

        let _ = fs::remove_file(path);
    }

    #[test]
    fn schema_v3_disk_cache_round_trip_and_v2_purge() {
        let path = temp_cache_path("cache_v3");
        // 1. Write legacy schema-v2 file with bogus English word -> loading must purge it to v3!
        fs::write(
            &path,
            r#"{"__schema_version__": 2, "French::bogusold": {"term": "bogusold", "gloss": "x", "meaning": "legacy", "source": "web"}}"#,
        )
        .unwrap();
        {
            let r1 = SlangResolver::new(Some(path.clone()));
            r1.set_web_lookup_enabled(false);
            assert!(r1.match_builtin("French", "un bogusold ici").is_empty());
            r1.insert_cached_note(
                "Spanish",
                &SlangNote {
                    term: "chambear".into(),
                    literal: "grinding at work".into(),
                    meaning: "Working hard / on the grind (Latin American slang)".into(),
                    lang: "Spanish".into(),
                    source: "web (Wiktionary)".into(),
                },
            );
        }

        // 2. Reload from disk -> v3 cache entry survives intact!
        let r2 = SlangResolver::new(Some(path.clone()));
        r2.set_web_lookup_enabled(false);
        let hits = r2.match_builtin("Spanish", "Hoy toca chambear duro");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].term, "chambear");
        assert_eq!(hits[0].source, "web (Wiktionary)");

        // 3. Validate URL host allowlist security guard
        assert!(is_allowed_https_url("https://en.wiktionary.org/api/rest_v1/page/definition/seum"));
        assert!(is_allowed_https_url("https://api.urbandictionary.com/v0/define?term=seum"));
        assert!(is_allowed_https_url("https://html.duckduckgo.com/html/?q=dasurv+tagalog+slang"));
        assert!(is_allowed_https_url("https://www.reddit.com/search.json?q=dasurv+slang&limit=4"));
        assert!(!is_allowed_https_url("http://en.wiktionary.org/api/rest_v1/page/definition/seum"));
        assert!(!is_allowed_https_url("https://evil.example.com/slang"));

        let _ = fs::remove_file(path);
    }

    #[test]
    fn elongated_slang_normalization_and_expanded_tagalog_genz() {
        let path = temp_cache_path("elong");
        let resolver = SlangResolver::new(Some(path.clone()));
        resolver.set_web_lookup_enabled(false);

        let tl = resolver.match_builtin(
            "Filipino",
            "Sobraaaang laftrip nun, naolll talaga omsim!",
        );
        assert!(tl.iter().any(|n| n.term.eq_ignore_ascii_case("sobraaaang") && n.literal.contains("super")));
        assert!(tl.iter().any(|n| n.term.eq_ignore_ascii_case("laftrip")));
        assert!(tl.iter().any(|n| n.term.eq_ignore_ascii_case("naolll")));
        assert!(tl.iter().any(|n| n.term.eq_ignore_ascii_case("omsim")));

        let en = resolver.match_builtin("English", "Sheeeesh that food is bussiiin no cap");
        assert!(en.iter().any(|n| n.term.eq_ignore_ascii_case("sheeeesh")));
        assert!(en.iter().any(|n| n.term.eq_ignore_ascii_case("bussiiin")));
        assert!(en.iter().any(|n| n.term.eq_ignore_ascii_case("no cap")));

        let _ = fs::remove_file(path);
    }

    #[test]
    fn common_word_stoplist_blocks_bogus_urbandict_on_timber_and_everyday_words() {
        let path = temp_cache_path("stoplist");
        let resolver = SlangResolver::new(Some(path.clone()));
        resolver.set_web_lookup_enabled(false);

        for word in ["timber", "water", "table", "house", "friend", "place", "people", "sound", "button", "ears"] {
            assert!(is_ordinary_word(word), "{word} must be blocked by ordinary-word stoplist");
        }
        assert!(!is_ordinary_word("zorbax"));
        assert!(!is_ordinary_word("dasurv"));

        // Exact bug from voice.log: Tagalog utterance translated to "So, it's just timber..."
        let cands = resolver.find_unknown_candidates(
            "Tagalog",
            "Kaya parang timber lang na kinuha sa lugar niya.",
            "So, it's just timber that's been taken away from the place where it belonged.",
            &HashSet::new(),
        );
        assert!(
            !cands.iter().any(|c| c == "timber" || c == "place"),
            "timber/place must NEVER be queued for web lookup: {cands:?}"
        );

        // Force lookup (`?`) also skips ordinary English words
        let forced = SlangResolver::extract_force_lookup_terms(
            "Check the timber button near the water and ears",
            &[],
        );
        assert!(forced.is_empty(), "ordinary words should be filtered out of force lookup: {forced:?}");

        let _ = fs::remove_file(path);
    }

    #[test]
    fn ddg_html_reddit_json_urban_parser_scorer_and_rag_synthesizer() {
        let ddg_fixture = r##"
            <div class="result results_links">
                <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fpinoydictionary.com%2Fword%2Fforda">What does &quot;forda&quot; mean in Filipino slang?</a>
                <a class="result__snippet" href="#">In Filipino TikTok slang, forda is short for &quot;for the&quot; and is used humorously before activities.</a>
            </div>
            <div class="result result--ad">
                <a class="result__a" href="https://duckduckgo.com/y.js?ad_provider=test">Buy Forda Casino Promo Code</a>
                <span class="badge--ad">Ad</span>
                <a class="result__snippet" href="#">Free download buy now discount casino!</a>
            </div>
        "##;
        let ddg_snips = parse_ddg_html(ddg_fixture);
        assert_eq!(ddg_snips.len(), 1, "ad result must be skipped");
        assert_eq!(ddg_snips[0].source, "Search");
        assert!(ddg_snips[0].url.contains("pinoydictionary.com"));

        let reddit_fixture: Value = serde_json::from_str(
            r#"{
                "data": {
                    "children": [
                        {
                            "data": {
                                "title": "What does 'forda' mean in Tagalog slang?",
                                "selftext": "In Pinoy internet lingo, forda means \"for the\" (e.g. forda ferson = for the person).",
                                "subreddit": "Philippines",
                                "permalink": "/r/Philippines/comments/abc/forda/",
                                "score": 85,
                                "over_18": false
                            }
                        },
                        {
                            "data": {
                                "title": "NSFW post",
                                "selftext": "ignored",
                                "over_18": true
                            }
                        }
                    ]
                }
            }"#,
        )
        .unwrap();
        let reddit_snips = parse_reddit_json(&reddit_fixture);
        assert_eq!(reddit_snips.len(), 1, "NSFW Reddit post must be filtered");
        assert_eq!(reddit_snips[0].source, "Reddit");

        // UrbanDict fuzzy mismatch ("slimbar" vs "Slimber") MUST be rejected!
        let ud_mismatch: Value = serde_json::from_str(
            r#"{"list": [{"word": "Slimber", "definition": "slim and limber", "thumbs_up": 50, "thumbs_down": 2}]}"#,
        )
        .unwrap();
        assert!(parse_urban_json(&ud_mismatch, "slimbar").is_empty());

        let mut all = ddg_snips;
        all.extend(reddit_snips);
        let (note, score) = synthesize_rag_note(
            "forda",
            "Filipino",
            "Forda ferson na naman tayo today",
            &all,
        )
        .expect("should synthesize validated web RAG note");
        assert!(score >= RAG_MIN_SCORE);
        assert!(note.is_web_rag());
        assert_eq!(note.literal, "for the");
        assert!(
            note.mt_glossary_pair().is_some(),
            "validated web RAG note with clean <=6-word gloss feeds HY-MT1.5"
        );

        // Spam snippet must be rejected
        let spam = vec![RagSnippet {
            source: "Search",
            title: "Buy now casino promo code".into(),
            text: "Free download discount casino bet now forda".into(),
            url: "https://spam.example".into(),
            votes: 0,
        }];
        assert!(synthesize_rag_note("forda", "Filipino", "forda ferson", &spam).is_none());
    }

    #[test]
    fn durable_rag_cache_persists_across_filipino_and_tagalog_reloads() {
        let path = temp_cache_path("durable_rag");
        {
            let r1 = SlangResolver::new(Some(path.clone()));
            r1.set_web_lookup_enabled(false);
            r1.insert_cached_note(
                "Filipino",
                &SlangNote {
                    term: "forda".into(),
                    literal: "for the".into(),
                    meaning: "Filipino TikTok slang contraction of 'for the'".into(),
                    lang: "Filipino".into(),
                    source: "web RAG (Reddit)".into(),
                },
            );
        }
        let r2 = SlangResolver::new(Some(path.clone()));
        r2.set_web_lookup_enabled(false);
        let hits = r2.match_builtin("Tagalog", "Forda ferson na naman");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].source, "web RAG (Reddit)");
        assert_eq!(hits[0].literal, "for the");
        let gl = extract_mt_glossary(&hits, "Tagalog");
        assert_eq!(gl, vec![("Forda".to_string(), "for the".to_string())]);
        let _ = fs::remove_file(path);
    }

    #[test]
    fn ddg_div_snippet_and_multibyte_utf8_truncation_never_panic() {
        // Construct >1200-byte multibyte UTF-8 body WITHOUT closing tag -> must NOT panic on byte 1200!
        let big_utf8 = "สวัสดีครับ—日本語—ñ ".repeat(90); // > 2000 bytes, multibyte chars everywhere
        let html = format!(
            r#"<div class="result"><a class="result__a" href="https://example.com/a">Title {big_utf8}</a><div class="result__snippet">{big_utf8}</div></div>"#
        );
        let snips = parse_ddg_html(&html);
        assert_eq!(snips.len(), 1);
        assert!(!snips[0].text.is_empty());

        // Validated English Web RAG cache entry MUST be replayed offline by match_builtin!
        let path = temp_cache_path("en_rag_replay");
        let r = SlangResolver::new(Some(path.clone()));
        r.set_web_lookup_enabled(false);
        r.insert_cached_note(
            "English",
            &SlangNote {
                term: "glorpmaxxing".into(),
                literal: "going all out".into(),
                meaning: "Going all out in an absurdly committed way (internet slang)".into(),
                lang: "English".into(),
                source: "web RAG (Reddit)".into(),
            },
        );
        let hits = r.match_builtin("English", "Bro is totally glorpmaxxing right now");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].source, "web RAG (Reddit)");
        let _ = fs::remove_file(path);

        // Regression: Spanish, Italian, and Indonesian sentences MUST NOT false-trigger Tagalog!
        assert!(!crate::engine::is_tagalog_or_taglish("Pero gusto mucho esta musica"));
        assert!(!crate::engine::is_tagalog_or_taglish("Di gusto italiano"));
        assert!(!crate::engine::is_tagalog_or_taglish("alam sayang mahal sekali"));
        // Real short Filipino/Taglish MUST still trigger!
        assert!(crate::engine::is_tagalog_or_taglish("Di mo."));
        assert!(crate::engine::is_tagalog_or_taglish("Wait lang pre"));
        assert!(crate::engine::is_tagalog_or_taglish("Tara na"));
        assert!(crate::engine::is_tagalog_or_taglish("Oo nga eh"));
    }

    #[test]
    #[ignore = "Live internet test for Web RAG sources (run explicitly with --ignored --nocapture)"]
    fn live_web_rag_real_internet_smoke_test() {
        let path = temp_cache_path("live_net");
        let r = SlangResolver::new(Some(path.clone()));
        r.set_web_lookup_enabled(true);
        for (lang, term, ctx) in [
            ("Filipino", "forda", "Forda ferson na naman tayo today"),
            ("Filipino", "charot", "Ang pogi mo naman charot lang"),
            ("English", "rizz", "He has unspoken rizz"),
            ("English", "bussin", "That ramen is bussin"),
        ] {
            let note = r
                .lookup_term_web_with_context(term, lang, ctx, true, None)
                .unwrap_or_else(|| panic!("expected live web RAG hit for {lang}/{term}"));
            eprintln!("LIVE_RAG [{lang}] {term} => {note:?}");
            assert!(
                !note.meaning.contains(".mw-parser-output"),
                "Wiktionary CSS must be stripped from {term}: {:?}",
                note.meaning
            );
            if term == "forda" {
                assert!(
                    !note.meaning.to_lowercase().contains("nominative"),
                    "forda must NOT hit Latin Wiktionary inflection: {:?}",
                    note.meaning
                );
            }
        }
        let _ = fs::remove_file(path);
    }
}
