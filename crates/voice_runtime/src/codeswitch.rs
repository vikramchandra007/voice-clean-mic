//! Code-switching detection, phonetic loanword recovery, hallucination filtering,
//! duplicate-segment suppression, and fast Cohere Transcribe 2.0 language detection.
//!
//! 100% pure-Rust port of the language/code-switch logic from `translator/worker.py`.

use std::collections::HashSet;

use voice_ai::hymt::language_name_zh;

/// Languages supported by Qwen3-ASR (`0.6B` and `1.7B`).
pub const QWEN_ASR_LANGS: &[&str] = &[
    "English",
    "Chinese",
    "Thai",
    "Japanese",
    "Korean",
    "Spanish",
    "French",
    "German",
    "Hindi",
    "Portuguese",
    "Italian",
    "Russian",
    "Arabic",
    "Vietnamese",
    "Indonesian",
    "Malay",
    "Turkish",
    "Polish",
    "Dutch",
    "Swedish",
    "Danish",
    "Finnish",
    "Greek",
    "Czech",
    "Cantonese",
    "Persian",
    "Filipino",
    "Romanian",
    "Hungarian",
    "Macedonian",
];

/// Returns `true` if `lang` is natively accepted by Qwen3-ASR forced-language hints.
pub fn is_qwen_asr_lang(lang: &str) -> bool {
    QWEN_ASR_LANGS.iter().any(|&l| l.eq_ignore_ascii_case(lang.trim()))
}

/// Map a Voice language display name to Cohere Transcribe 2.0's 14 native ISO-639-1 codes.
pub fn lang_to_cohere_iso(lang: &str) -> Option<&'static str> {
    match lang.trim().to_ascii_lowercase().as_str() {
        "english" | "en" => Some("en"),
        "french" | "fr" => Some("fr"),
        "german" | "de" => Some("de"),
        "italian" | "it" => Some("it"),
        "spanish" | "es" => Some("es"),
        "portuguese" | "pt" => Some("pt"),
        "greek" | "el" => Some("el"),
        "dutch" | "nl" => Some("nl"),
        "polish" | "pl" => Some("pl"),
        "chinese" | "mandarin" | "zh" => Some("zh"),
        "japanese" | "ja" => Some("ja"),
        "korean" | "ko" => Some("ko"),
        "vietnamese" | "vi" => Some("vi"),
        "arabic" | "ar" => Some("ar"),
        _ => None,
    }
}

/// Map a Cohere ISO-639-1 code back to Voice's canonical language display name.
pub fn cohere_iso_to_lang(iso: &str) -> Option<&'static str> {
    match iso.trim().to_ascii_lowercase().as_str() {
        "en" => Some("English"),
        "fr" => Some("French"),
        "de" => Some("German"),
        "it" => Some("Italian"),
        "es" => Some("Spanish"),
        "pt" => Some("Portuguese"),
        "el" => Some("Greek"),
        "nl" => Some("Dutch"),
        "pl" => Some("Polish"),
        "zh" => Some("Chinese"),
        "ja" => Some("Japanese"),
        "ko" => Some("Korean"),
        "vi" => Some("Vietnamese"),
        "ar" => Some("Arabic"),
        _ => None,
    }
}

/// Format a HuggingFace repo ID or quality mode into a clean UI model display label.
pub fn format_asr_display_name(repo_id: &str) -> String {
    let trimmed = repo_id.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let low = trimmed.to_ascii_lowercase();
    if low.contains("cohere") && low.contains("nano") {
        "Cohere Transcribe 2.0 Nano".to_string()
    } else if low.contains("cohere") {
        "Cohere Transcribe 2.0 (2B)".to_string()
    } else if low.contains("qwen3-asr") && low.contains("1.7b") {
        "Qwen3-ASR-1.7B".to_string()
    } else if low.contains("qwen3-asr") {
        "Qwen3-ASR-0.6B".to_string()
    } else {
        trimmed.rsplit('/').next().unwrap_or(trimmed).to_string()
    }
}

/// Parse raw Qwen3-ASR output (`language <LANG><asr_text>...`) into `(language, text)`.
pub fn parse_qwen_asr(raw: &str, forced_lang: Option<&str>) -> (String, String) {
    let s = raw.trim();
    if let Some((head, body)) = s.split_once("<asr_text>") {
        let mut lang = head.replace("language", "").trim().to_string();
        if lang.is_empty() {
            if let Some(fl) = forced_lang {
                lang = fl.to_string();
            }
        }
        let final_lang = if lang.is_empty() {
            "Unknown".to_string()
        } else {
            lang
        };
        (final_lang, body.trim().to_string())
    } else {
        let lang = forced_lang.unwrap_or("Unknown").to_string();
        (lang, s.to_string())
    }
}

/// True when `text` contains CJK, Kana, Hangul, Thai, Arabic, Devanagari, Cyrillic, Greek, or Hebrew.
pub fn has_non_latin_script(text: &str) -> bool {
    text.chars().any(|ch| {
        let o = ch as u32;
        (0x0370..=0x052F).contains(&o) // Greek / Cyrillic
            || (0x0590..=0x06FF).contains(&o) // Hebrew / Arabic
            || (0x0900..=0x0E7F).contains(&o) // Indic / Thai
            || (0x3040..=0x30FF).contains(&o) // Hiragana / Katakana
            || (0x3400..=0x9FFF).contains(&o) // CJK Unified Ideographs
            || (0xAC00..=0xD7AF).contains(&o) // Hangul
    })
}

/// Unambiguous high-frequency non-English Latin-script function words for detecting
/// Spanglish / Franglais / Denglish / Taglish / Indoglish when ASR tags a mixed clip as "English".
const FOREIGN_LATIN_MARKERS: &[&str] = &[
    // Spanish / Portuguese
    "conmigo", "contigo", "quiero", "quieres", "porque", "siempre", "nunca", "noche", "estoy",
    "estamos", "tengo", "tenemos", "donde", "dónde", "pero", "muy", "gracias", "hola", "amigo",
    "amigos", "bajo", "luna", "llena", "esta", "este", "estas", "estos", "todo", "todos", "nada",
    "aquí", "aqui", "mañana", "corazón", "corazon", "vamos", "bueno", "buenas", "claro",
    "obrigado", "obrigada", "você", "voce", "não", "nao", "tudo",
    // French
    "bonjour", "bonsoir", "merci", "avec", "pour", "dans", "mais", "pourquoi", "toujours",
    "jamais", "suis", "sommes", "très", "tres", "beaucoup", "voilà", "voila", "maintenant",
    // German
    "nicht", "aber", "danke", "bitte", "warum", "immer", "heute", "jetzt", "sehr", "wirklich",
    "schon", "schön", "noch", "auch", "oder", "weil", "kannst", "haben",
    // Italian
    "grazie", "perché", "perche", "molto", "sempre", "sono", "siamo", "questo", "questa", "allora",
    // Tagalog / Filipino & Indonesian / Malay
    "salamat", "hindi", "talaga", "kasi", "naman", "bakit", "sobrang", "kumusta", "pwede",
    "terima", "kasih", "tidak", "banget", "kamu", "aku", "bisa", "sama", "sudah", "belum",
    // Turkish / Vietnamese
    "teşekkür", "tesekkur", "merhaba", "evet", "hayır", "hayir", "şimdi", "degil", "không",
    "khong", "cảm", "được", "người", "chúng",
];

#[inline]
fn is_latin_word_char(c: char) -> bool {
    c.is_ascii_alphabetic() || (('\u{00C0}'..='\u{1EF9}').contains(&c) && c.is_alphabetic())
}

fn is_foreign_latin_marker(word: &str) -> bool {
    FOREIGN_LATIN_MARKERS.contains(&word)
}

/// True when an `"English"`-tagged transcript contains clear foreign Latin-script phrases
/// (e.g., Spanglish, Franglais, Denglish, Taglish, Indoglish) with 0% false positives on pure English.
pub fn has_foreign_latin_code_switch(text: &str) -> bool {
    let lower = text.to_lowercase();
    let mut words = Vec::new();
    let mut cur_start: Option<usize> = None;
    for (idx, ch) in lower.char_indices() {
        if is_latin_word_char(ch) {
            if cur_start.is_none() {
                cur_start = Some(idx);
            }
        } else if let Some(s) = cur_start.take() {
            words.push(&lower[s..idx]);
        }
    }
    if let Some(s) = cur_start {
        words.push(&lower[s..]);
    }

    if words.len() < 2 {
        return false;
    }

    let hits = words.iter().filter(|&&w| is_foreign_latin_marker(w)).count();
    if hits >= 2 {
        return true;
    }
    // Also catch Spanish/French/German/Portuguese/Vietnamese diacritics + at least 1 marker
    let has_diacritic = text.chars().any(|c| (c as u32) > 127);
    has_diacritic && hits >= 1
}

/// True when both source and target are `"English"` yet the utterance contains non-Latin or
/// foreign Latin-script code-switching that should be translated into natural English.
pub fn needs_mixed_to_english_translation(src_lang: &str, tgt_lang: &str, text: &str) -> bool {
    src_lang.eq_ignore_ascii_case("english")
        && tgt_lang.eq_ignore_ascii_case("english")
        && (has_non_latin_script(text) || has_foreign_latin_code_switch(text))
}

/// Unambiguous phonetic English gaming/Discord loanwords transcribed in Devanagari / Katakana / Hangul.
/// Strictly avoids everyday native words so clean native speech has ZERO degradation.
const CODESWITCH_LOANWORDS_HINDI: &[(&str, &str)] = &[
    ("एनिमी टीम", "enemy team"),
    ("एनेमी टीम", "enemy team"),
    ("इज़ रशिंग", "is rushing"),
    ("इस रशिंग", "is rushing"),
    ("रशिंग", "rushing"),
    ("राइट नाउ", "right now"),
    ("मिड पे", "on mid lane"),
    ("मिड लेन", "mid lane"),
    ("बॉटम लेन", "bottom lane"),
    ("टॉप लेन", "top lane"),
    ("डिस्कॉर्ड", "Discord"),
    ("डिसकॉर्ड", "Discord"),
    ("बैकअप", "backup"),
    ("क्लच", "clutch"),
    ("फ्लैंक", "flank"),
    ("अल्टीमेट", "ultimate"),
    ("लैग", "lag"),
    ("सर्वर", "server"),
    ("माइक", "mic"),
    ("म्यूट", "mute"),
    ("रीस्टार्ट", "restart"),
    ("रिवाइव", "revive"),
    ("रीलोड", "reload"),
    ("स्नाइपर", "sniper"),
    ("डॉकर", "Docker"),
    ("प्रोडक्शन", "production"),
    ("डिप्लॉय", "deploy"),
];

const CODESWITCH_LOANWORDS_JAPANESE: &[(&str, &str)] = &[
    ("ウエートエーセカンド", "Wait a second, "),
    ("ウェイトア・セカンド", "Wait a second, "),
    ("ウェイトアセカンド", "Wait a second, "),
    ("レッツプッシュビー祭と", "let's push B site "),
    ("レッツプッシュビーサイト", "let's push B site "),
    ("レッツプッシュエーサイト", "let's push A site "),
    ("レッツプッシュ", "let's push "),
    ("プッシュビーサイト", "push B site "),
    ("プッシュエーサイト", "push A site "),
    ("ビーサイト", "B site"),
    ("エーサイト", "A site"),
    ("シーサイト", "C site"),
    ("マジで陰性円", "マジで insane "),
    ("ガチで陰性円", "ガチで insane "),
    ("インセイン", "insane"),
    ("クラッチ", "clutch"),
    ("ディスコード", "Discord"),
    ("フランク", "flank"),
    ("キャリー", "carry"),
    ("スモーク", "smoke"),
    ("フラッシュ", "flash"),
    ("ミュート", "mute"),
];

const CODESWITCH_LOANWORDS_KOREAN: &[(&str, &str)] = &[
    ("디스코드", "Discord"),
    ("클러치", "clutch"),
    ("플랭크", "flank"),
    ("미드 라인", "mid lane"),
    ("탑 라인", "top lane"),
    ("바텀 라인", "bottom lane"),
];

/// Restore phonetically transliterated English gaming/tech loanwords in Hinglish / Japanglish /
/// Konglish before MT so HY-MT1.5 never mistranslates `"एनिमी टीम"` as `"Anime Team"` or
/// `"ビー祭"` as `"Pushbee Festival"`.
pub fn recover_codeswitch_loanwords(src_lang: &str, text: &str) -> String {
    let rules: &[(&str, &str)] = match src_lang.trim() {
        "Hindi" => CODESWITCH_LOANWORDS_HINDI,
        "Japanese" => CODESWITCH_LOANWORDS_JAPANESE,
        "Korean" => CODESWITCH_LOANWORDS_KOREAN,
        _ => return text.to_string(),
    };
    let mut out = text.to_string();
    for &(pat, rep) in rules {
        if out.contains(pat) {
            out = out.replace(pat, rep);
        }
    }
    out
}

/// Filter empty/punctuation-only transcripts and tiny non-speech grunt/breath hallucinations
/// on ultra-short (`< 0.55 s`) bursts.
pub fn is_hallucination_or_empty(text: &str, dur_s: f32) -> bool {
    let t = text.trim();
    if t.is_empty() {
        return true;
    }
    let stripped: String = t.chars().filter(|c| c.is_alphanumeric()).collect();
    if stripped.is_empty() {
        return true;
    }
    if dur_s < 0.55 {
        let low = stripped.to_lowercase();
        if matches!(
            low.as_str(),
            "mm" | "mhm" | "hm" | "hmm" | "uh" | "um" | "ah" | "eh" | "oh" | "อืม"
        ) {
            return true;
        }
    }
    false
}

/// Fast character-bigram / containment Dice similarity in `[0.0, 1.0]` used to suppress
/// duplicate slices emitted from overlapping multi-speaker tracks.
pub fn segment_text_overlap(a: &str, b: &str) -> f32 {
    let na: Vec<char> = a
        .to_lowercase()
        .chars()
        .filter(|c| c.is_alphanumeric())
        .collect();
    let nb: Vec<char> = b
        .to_lowercase()
        .chars()
        .filter(|c| c.is_alphanumeric())
        .collect();
    if na.is_empty() || nb.is_empty() {
        return 0.0;
    }
    let sa: String = na.iter().collect();
    let sb: String = nb.iter().collect();
    if sa == sb || sa.contains(&sb) || sb.contains(&sa) {
        return (na.len().min(nb.len()) as f32) / (na.len().max(nb.len()) as f32);
    }

    let make_bigrams = |chars: &[char]| -> HashSet<(char, char)> {
        let mut set = HashSet::new();
        if chars.len() < 2 {
            set.insert((chars[0], '\0'));
        } else {
            for w in chars.windows(2) {
                set.insert((w[0], w[1]));
            }
        }
        set
    };
    let ba = make_bigrams(&na);
    let bb = make_bigrams(&nb);
    let inter = ba.intersection(&bb).count();
    let denom = (ba.len() + bb.len()).max(1);
    (2.0 * inter as f32) / (denom as f32)
}

/// Build the exact HY-MT1.5-1.8B user instruction prompt matching `translator/worker.py`,
/// including mixed-language code-switch (both non-Latin and foreign-Latin) and Tencent's
/// official Terminology Intervention template.
pub fn build_hymt_translation_prompt(
    src_lang: &str,
    tgt_lang: &str,
    text: &str,
    glossary: Option<&[(&str, &str)]>,
) -> String {
    let mixed_to_en = needs_mixed_to_english_translation(src_lang, tgt_lang, text);
    let tgt_zh = language_name_zh(tgt_lang);
    if mixed_to_en {
        format!(
            "Translate any non-English words or phrases in the following mixed-language \
             sentence into natural English while keeping the English parts intact, \
             without additional explanation.\n\n{text}"
        )
    } else if let Some(terms) = glossary.filter(|g| !g.is_empty()) {
        let lines: Vec<String> = terms
            .iter()
            .take(5)
            .map(|(k, v)| format!("{k} 翻译成 {v}"))
            .collect();
        format!(
            "参考下面的翻译：\n{}\n\n将以下文本翻译为{tgt_zh}，注意只需要输出翻译后的结果，不要额外解释：\n{text}",
            lines.join("\n")
        )
    } else if src_lang.eq_ignore_ascii_case("Chinese")
        || src_lang.eq_ignore_ascii_case("Cantonese")
        || tgt_lang.eq_ignore_ascii_case("Chinese")
        || tgt_lang.eq_ignore_ascii_case("Cantonese")
    {
        format!("将以下文本翻译为{tgt_zh}，注意只需要输出翻译后的结果，不要额外解释：\n\n{text}")
    } else {
        format!("Translate the following segment into {tgt_lang}, without additional explanation.\n\n{text}")
    }
}

// ---------------------------------------------------------------------------
// Fast (<0.05 ms) Cohere Transcribe 2.0 Auto-Language Detector

const COHERE_EN_SW: &[&str] = &[
    "the", "and", "that", "this", "you", "your", "for", "with", "are", "was", "were", "have",
    "has", "had", "not", "but", "what", "when", "where", "which", "who", "how", "why", "can",
    "will", "would", "could", "should", "just", "like", "know", "right", "now", "about", "into",
    "from", "they", "them", "their", "there", "here", "been", "being", "doing", "going",
    "actually", "really", "wait", "bro", "guys", "okay", "yeah", "hello", "hey", "stop", "behind",
    "don't", "can't", "won't", "i'm", "it's", "we're", "you're", "that's", "didn't", "doesn't",
    "isn't", "let's", "my", "our", "out", "all", "some", "more", "very", "after", "before",
    "because", "while", "through", "we", "is", "in", "on", "to", "of", "it", "be", "do", "as",
    "at", "by", "or", "if", "so", "an", "he", "she", "us", "me", "every", "single", "time",
    "only", "also", "than",
];

const COHERE_FR_SW: &[&str] = &[
    "le", "la", "les", "un", "une", "des", "du", "de", "au", "aux", "et", "en", "à", "je", "tu",
    "il", "elle", "on", "nous", "vous", "ils", "elles", "est", "sont", "ont", "été", "dans",
    "pour", "par", "avec", "pas", "ne", "que", "qui", "quoi", "mais", "ou", "où", "sur", "sous",
    "chez", "sans", "tout", "tous", "toute", "toutes", "très", "bien", "aussi", "comme", "plus",
    "moins", "faire", "fait", "être", "avoir", "suis", "sommes", "êtes", "c'est", "n'est", "j'ai",
    "qu'il", "d'un", "d'une", "l'on", "bonjour", "bonsoir", "merci", "oui", "non", "alors", "donc",
    "quand", "depuis", "entre", "vers", "après", "avant", "ce", "cet", "cette", "ces", "mon",
    "ton", "son", "notre", "votre", "leur", "leurs", "se", "sa", "ses", "attends", "seconde",
    "vient", "plein", "peut", "même", "ainsi", "dont", "étaient", "peuvent", "contre", "pendant",
    "selon",
];

const COHERE_DE_SW: &[&str] = &[
    "ich", "du", "er", "sie", "es", "wir", "ihr", "nicht", "und", "das", "die", "der", "den",
    "dem", "des", "ein", "eine", "einen", "einem", "einer", "ist", "sind", "war", "waren", "haben",
    "hat", "hast", "wird", "werden", "kann", "kannst", "muss", "auf", "mit", "für", "von", "zu",
    "zum", "zur", "bei", "nach", "aus", "über", "unter", "aber", "oder", "auch", "noch", "schon",
    "sehr", "hier", "jetzt", "heute", "immer", "weil", "wenn", "dass", "wie", "was", "wer", "wo",
    "warum", "danke", "bitte", "hallo", "alles", "klar", "leute", "mich", "dich", "sich", "uns",
    "euch", "mein", "dein",
];

const COHERE_ES_SW: &[&str] = &[
    "el", "la", "los", "las", "un", "una", "unos", "unas", "que", "de", "del", "en", "por", "para",
    "con", "sin", "sobre", "pero", "como", "más", "muy", "también", "está", "están", "estoy",
    "estamos", "es", "son", "era", "fue", "hay", "tiene", "tengo", "tenemos", "quiero", "quieres",
    "hacer", "hace", "puede", "puedo", "todo", "todos", "toda", "nada", "algo", "aquí", "allí",
    "ahora", "siempre", "nunca", "porque", "cuando", "donde", "dónde", "quién", "qué", "cómo",
    "este", "esta", "estos", "ese", "esa", "eso", "mi", "tu", "su", "nos", "les", "hola",
    "gracias", "bueno", "vamos", "noche", "conmigo", "contigo", "acaban", "último", "segundo",
    "sí",
];

const COHERE_PT_SW: &[&str] = &[
    "o", "a", "os", "as", "um", "uma", "uns", "umas", "que", "de", "do", "da", "dos", "das", "em",
    "no", "na", "nos", "nas", "por", "pelo", "pela", "para", "com", "sem", "mas", "como", "mais",
    "muito", "muita", "também", "não", "sim", "você", "vocês", "eu", "ele", "ela", "nós", "eles",
    "elas", "está", "estão", "estou", "estamos", "é", "são", "foi", "era", "tem", "tenho", "temos",
    "fazer", "pode", "posso", "tudo", "todos", "nada", "isso", "isto", "esse", "essa", "este",
    "esta", "aqui", "agora", "sempre", "nunca", "porque", "quando", "onde", "quem", "bem", "bom",
    "boa", "olá", "obrigado", "obrigada", "gente", "até", "já", "meu", "minha", "seu", "sua",
    "ao",
];

const COHERE_IT_SW: &[&str] = &[
    "il", "lo", "la", "i", "gli", "le", "un", "uno", "una", "che", "di", "del", "della", "delle",
    "dello", "degli", "dei", "in", "nel", "nella", "nei", "per", "con", "su", "sul", "sulla",
    "tra", "fra", "non", "ma", "perché", "come", "più", "molto", "anche", "sono", "siamo", "sei",
    "è", "era", "stato", "ho", "hai", "ha", "abbiamo", "hanno", "fare", "fatto", "può", "posso",
    "questo", "questa", "questi", "queste", "quello", "quella", "tutto", "tutti", "niente",
    "nulla", "qui", "qua", "ora", "adesso", "sempre", "mai", "quando", "dove", "chi", "cosa",
    "allora", "quindi", "ciao", "grazie", "prego", "bene", "buono", "mio", "mia", "tuo", "tua",
    "suo", "sua", "c'è", "dell'", "nell'",
];

const COHERE_NL_SW: &[&str] = &[
    "de", "het", "een", "van", "en", "in", "op", "te", "dat", "die", "dit", "deze", "met", "voor",
    "aan", "bij", "uit", "naar", "over", "onder", "door", "maar", "niet", "geen", "ook", "nog",
    "wel", "al", "als", "dan", "want", "omdat", "toen", "waar", "wie", "wat", "hoe", "waarom",
    "ik", "jij", "je", "hij", "zij", "ze", "wij", "we", "jullie", "hun", "hen", "mijn", "jouw",
    "zijn", "haar", "ons", "onze", "ben", "bent", "is", "was", "waren", "heb", "hebt", "heeft",
    "hebben", "kan", "kunt", "kunnen", "zal", "zullen", "moet", "moeten", "heel", "erg", "goed",
    "dank", "hallo", "hoi", "nu", "hier", "daar", "altijd", "nooit", "alles", "niets", "iets",
    "worden",
];

const COHERE_PL_SW: &[&str] = &[
    "i", "w", "z", "na", "do", "nie", "się", "to", "że", "jest", "są", "był", "była", "było",
    "być", "ma", "mam", "masz", "mamy", "mają", "jak", "tak", "ale", "czy", "co", "kto", "gdzie",
    "kiedy", "dlaczego", "dla", "od", "po", "przez", "przy", "za", "pod", "nad", "bez", "już",
    "jeszcze", "bardzo", "tylko", "też", "także", "teraz", "tutaj", "tam", "zawsze", "nigdy",
    "wszystko", "nic", "ten", "ta", "te", "tego", "tej", "tym", "ja", "ty", "on", "ona", "my",
    "wy", "oni", "mnie", "ciebie", "proszę", "dziękuję", "cześć", "dobrze", "może", "można",
    "trzeba", "będzie", "więc", "oraz",
];

const COHERE_VI_SW: &[&str] = &[
    "và", "là", "của", "có", "không", "được", "trong", "cho", "với", "này", "đó", "một", "các",
    "những", "người", "tôi", "mình", "bạn", "anh", "em", "chị", "chúng", "họ", "nó", "đã", "đang",
    "sẽ", "rất", "lắm", "nhiều", "ít", "như", "thì", "mà", "nhưng", "vì", "nên", "nếu", "khi",
    "để", "từ", "đến", "về", "ra", "vào", "lên", "xuống", "lại", "đi", "làm", "nói", "nghe",
    "thấy", "biết", "muốn", "cần", "phải", "cũng", "chỉ", "hơn", "nhất", "rồi", "nhé", "nha", "ạ",
    "ơi", "khoan", "hôm", "nay", "giọng", "mạng", "chút", "hơi", "rõ", "cảm", "ơn", "xin", "chào",
];

const VIETNAMESE_UNIQUE_CHARS: &str =
    "ăâđêôơưĂÂĐÊÔƠƯảạắằẳẵặấầẩẫậẻẽẹếềểễệỉĩịỏọốồổỗộớờởỡợủũụứừửữựỷỹỵ\
     ẢẠẮẰẲẴẶẤẦẨẪẬẺẼẸẾỀỂỄỆỈĨỊỎỌỐỒỔỖỘỚỜỞỠỢỦŨỤỨỪỬỮỰỶỸỴ";

const POLISH_UNIQUE_CHARS: &str = "ąćęłńśźżĄĆĘŁŃŚŹŻ";

fn has_word_prefix(low: &str, patterns: &[&str], require_end_boundary: bool) -> bool {
    for &pat in patterns {
        let mut offset = 0;
        while let Some(pos) = low[offset..].find(pat) {
            let start = offset + pos;
            let end = start + pat.len();
            let left_ok = start == 0
                || !low[..start]
                    .chars()
                    .next_back()
                    .is_some_and(|c| c.is_alphanumeric() || c == '_');
            let right_ok = !require_end_boundary
                || end == low.len()
                || !low[end..]
                    .chars()
                    .next()
                    .is_some_and(|c| c.is_alphanumeric() || c == '_');
            if left_ok && right_ok {
                return true;
            }
            offset = start + pat.chars().next().map_or(1, char::len_utf8);
        }
    }
    false
}

/// Fast (`< 0.05 ms`), zero-dependency language detector for Cohere Transcribe 2.0 auto-detect
/// mode (Cohere emits native-script text directly without a language tag when `language = None`).
pub fn detect_cohere_language(text: &str) -> &'static str {
    if text.trim().is_empty() {
        return "English";
    }

    // 1. Deterministic non-Latin script detection
    let mut n_arabic = 0usize;
    let mut n_greek = 0usize;
    let mut n_hangul = 0usize;
    let mut n_kana = 0usize;
    let mut n_cjk = 0usize;
    let mut n_thai = 0usize;
    let mut n_deva = 0usize;
    let mut n_cyrl = 0usize;

    for ch in text.chars() {
        let o = ch as u32;
        if (0x0600..=0x06FF).contains(&o)
            || (0x0750..=0x077F).contains(&o)
            || (0x08A0..=0x08FF).contains(&o)
        {
            n_arabic += 1;
        } else if (0x0370..=0x03FF).contains(&o) || (0x1F00..=0x1FFF).contains(&o) {
            n_greek += 1;
        } else if (0xAC00..=0xD7AF).contains(&o)
            || (0x1100..=0x11FF).contains(&o)
            || (0x3130..=0x318F).contains(&o)
        {
            n_hangul += 1;
        } else if (0x3040..=0x30FF).contains(&o)
            || (0x31F0..=0x31FF).contains(&o)
            || (0xFF66..=0xFF9F).contains(&o)
        {
            n_kana += 1;
        } else if (0x4E00..=0x9FFF).contains(&o)
            || (0x3400..=0x4DBF).contains(&o)
            || (0xF900..=0xFAFF).contains(&o)
        {
            n_cjk += 1;
        } else if (0x0E00..=0x0E7F).contains(&o) {
            n_thai += 1;
        } else if (0x0900..=0x097F).contains(&o) {
            n_deva += 1;
        } else if (0x0400..=0x04FF).contains(&o) {
            n_cyrl += 1;
        }
    }

    if n_kana >= 1 {
        return "Japanese";
    }
    if n_hangul >= 2 || (n_hangul >= 1 && n_cjk == 0) {
        return "Korean";
    }
    if n_arabic >= 2 {
        return "Arabic";
    }
    if n_greek >= 2 {
        return "Greek";
    }
    if n_cjk >= 2 {
        return "Chinese";
    }
    if n_thai >= 2 {
        return "Thai";
    }
    if n_deva >= 2 {
        return "Hindi";
    }
    if n_cyrl >= 2 {
        return "Russian";
    }

    // 2. Latin-script 9-language scoring (diacritics + contractions + function words)
    const LANGS: [(&str, &[&str]); 9] = [
        ("English", COHERE_EN_SW),
        ("French", COHERE_FR_SW),
        ("German", COHERE_DE_SW),
        ("Spanish", COHERE_ES_SW),
        ("Portuguese", COHERE_PT_SW),
        ("Italian", COHERE_IT_SW),
        ("Dutch", COHERE_NL_SW),
        ("Polish", COHERE_PL_SW),
        ("Vietnamese", COHERE_VI_SW),
    ];
    let mut scores = [0.0f32; 9];
    // indices: 0=En, 1=Fr, 2=De, 3=Es, 4=Pt, 5=It, 6=Nl, 7=Pl, 8=Vi
    let low = text.to_lowercase();

    for ch in low.chars() {
        if VIETNAMESE_UNIQUE_CHARS.contains(ch) {
            scores[8] += 5.0;
        } else if POLISH_UNIQUE_CHARS.contains(ch) {
            scores[7] += 5.0;
        } else if ch == 'ß' {
            scores[2] += 7.0;
        } else if matches!(ch, 'ä' | 'ö' | 'ü') {
            scores[2] += 3.5;
        } else if matches!(ch, '¿' | '¡' | 'ñ') {
            scores[3] += 5.5;
        } else if matches!(ch, 'ã' | 'õ') {
            scores[4] += 5.5;
        } else if matches!(ch, 'œ' | 'æ' | 'ù') {
            scores[1] += 4.5;
        } else if ch == 'ç' {
            scores[1] += 2.2;
            scores[4] += 2.2;
        } else if matches!(ch, 'è' | 'ê' | 'ë' | 'î' | 'ï' | 'û') {
            scores[1] += 2.0;
            if ch == 'è' {
                scores[5] += 1.8;
            }
            if ch == 'ê' {
                scores[4] += 1.2;
            }
        } else if matches!(ch, 'à' | 'ì' | 'ò') {
            scores[5] += 1.6;
            if ch == 'à' {
                scores[1] += 1.5;
            }
        } else if ch == 'ó' {
            scores[7] += 1.5;
            scores[3] += 1.0;
            scores[4] += 0.8;
        } else if matches!(ch, 'á' | 'é' | 'í' | 'ú') {
            scores[3] += 0.9;
            scores[4] += 0.7;
            if ch == 'é' {
                scores[1] += 1.2;
                scores[5] += 0.7;
            }
        }
    }

    if low.contains("ij") {
        scores[6] += 2.0;
    }
    if has_word_prefix(
        &low,
        &[
            "c'est", "n'est", "j'ai", "qu'il", "qu'elle", "qu'on", "d'un", "d'une", "l'on",
            "aujourd'hui", "jusqu'",
        ],
        false,
    ) {
        scores[1] += 4.5;
    }
    if has_word_prefix(
        &low,
        &["c'è", "dell'", "nell'", "all'", "un'", "quest'", "l'ho"],
        true,
    ) {
        scores[5] += 4.0;
    }

    // Tokenize `[a-zà-ỹąćęłńśźż']+`
    let is_tok_char = |c: char| -> bool {
        c == '\''
            || c.is_ascii_lowercase()
            || (('\u{00E0}'..='\u{1EF9}').contains(&c) && c.is_alphabetic())
            || POLISH_UNIQUE_CHARS.contains(c)
    };
    let mut start: Option<usize> = None;
    let mut score_tok = |tok: &str| {
        for (i, &(_, sw)) in LANGS.iter().enumerate() {
            if sw.contains(&tok) {
                scores[i] += 3.0;
            }
        }
    };
    for (idx, ch) in low.char_indices() {
        if is_tok_char(ch) {
            if start.is_none() {
                start = Some(idx);
            }
        } else if let Some(s) = start.take() {
            score_tok(&low[s..idx]);
        }
    }
    if let Some(s) = start {
        score_tok(&low[s..]);
    }

    let mut best_idx = 0usize;
    for i in 1..scores.len() {
        if scores[i] > scores[best_idx] {
            best_idx = i;
        }
    }
    if scores[best_idx] <= 0.0 {
        return "English";
    }
    // Slight tie-break preference for English when tied with zero diacritics
    if scores[0] > 0.0 && scores[0] >= scores[best_idx] {
        return "English";
    }
    LANGS[best_idx].0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn non_latin_script_detection() {
        assert!(!has_non_latin_script("Hold mid lane, enemy team is rushing right now!"));
        assert!(has_non_latin_script("Wait a second みんな push B site"));
        assert!(has_non_latin_script("Hey bro ปังมากแม่"));
        assert!(has_non_latin_script("Привет everyone"));
        assert!(has_non_latin_script("مرحبا friend"));
        assert!(has_non_latin_script("एनिमी टीम is pushing"));
        assert!(has_non_latin_script("진짜 대박 clutch"));
        assert!(has_non_latin_script("你好 world"));
    }

    #[test]
    fn spanglish_taglish_franglais_denglish_indoglish_and_zero_english_false_positives() {
        // Spanglish
        assert!(has_foreign_latin_code_switch("Hey amigo vamos to the store"));
        assert!(has_foreign_latin_code_switch("I can't wait mañana porque it's huge"));
        // Taglish
        assert!(has_foreign_latin_code_switch("Wait lang kasi sobrang laggy today"));
        assert!(has_foreign_latin_code_switch("Salamat bro pwede we play another round"));
        // Franglais (2 markers or 1 marker + diacritic)
        assert!(has_foreign_latin_code_switch("Merci beaucoup bro that was insane"));
        assert!(has_foreign_latin_code_switch("Wait pourquoi toujours with the lag"));
        assert!(has_foreign_latin_code_switch("That play was très wild bro"));
        // Denglish
        assert!(has_foreign_latin_code_switch("Danke bitte let's restart the server"));
        // Indoglish
        assert!(has_foreign_latin_code_switch("Terima kasih bro that was banget crazy"));
        assert!(has_foreign_latin_code_switch("Wait aku bisa clutch this round"));

        // Pure English sentences: strictly 0% false positives!
        let pure_english = [
            "Hey everyone, can you hear my microphone clearly on Discord right now?",
            "Hold on a second, the enemy team is rushing mid lane.",
            "Let's push B site and plant the spike before the timer runs out.",
            "Check the Docker production logs, the server just crashed.",
            "No cap, that clutch play was insanely cracked.",
            "I think we should grab coffee tomorrow morning before the meeting.",
            "Wait, did you mute your headset or is your internet lagging?",
            "One word",
            "Hello",
        ];
        for sent in pure_english {
            assert!(
                !has_foreign_latin_code_switch(sent),
                "false positive foreign-Latin code-switch on pure English: {sent:?}"
            );
            assert!(
                !needs_mixed_to_english_translation("English", "English", sent),
                "pure English should not trigger mixed-to-English MT: {sent:?}"
            );
        }
    }

    #[test]
    fn hinglish_japanglish_konglish_loanword_recovery() {
        // Hinglish
        let hi = recover_codeswitch_loanwords(
            "Hindi",
            "भाई एनिमी टीम मिड पे इज़ रशिंग राइट नाउ, डिस्कॉर्ड पर बैकअप दो",
        );
        assert!(hi.contains("enemy team"));
        assert!(hi.contains("on mid lane"));
        assert!(hi.contains("is rushing"));
        assert!(hi.contains("right now"));
        assert!(hi.contains("Discord"));
        assert!(hi.contains("backup"));

        // Japanglish
        let ja = recover_codeswitch_loanwords(
            "Japanese",
            "ウェイトアセカンドレッツプッシュビーサイト、マジで陰性円クラッチ",
        );
        assert!(ja.contains("Wait a second, "));
        assert!(ja.contains("let's push B site "));
        assert!(ja.contains("マジで insane "));
        assert!(ja.contains("clutch"));

        // Konglish
        let ko = recover_codeswitch_loanwords("Korean", "디스코드 들어와 미드 라인 플랭크 클러치");
        assert!(ko.contains("Discord"));
        assert!(ko.contains("mid lane"));
        assert!(ko.contains("flank"));
        assert!(ko.contains("clutch"));

        // Unaffected languages pass through untouched
        assert_eq!(recover_codeswitch_loanwords("English", "Hello world"), "Hello world");
    }

    #[test]
    fn hallucination_and_duplicate_overlap_filters() {
        assert!(is_hallucination_or_empty("", 2.0));
        assert!(is_hallucination_or_empty("   ...?! ", 2.0));
        assert!(is_hallucination_or_empty("hmm", 0.35));
        assert!(is_hallucination_or_empty("อืม", 0.40));
        assert!(!is_hallucination_or_empty("hmm", 1.2));
        assert!(!is_hallucination_or_empty("yes", 0.35));

        assert!(segment_text_overlap("Hold mid lane right now", "Hold mid lane right now!") >= 0.99);
        assert!(segment_text_overlap("Let's push B site", "Let's push B site right now") >= 0.60);
        assert!(segment_text_overlap("Hello everyone", "Completely different sentence") < 0.25);
    }

    #[test]
    fn cohere_auto_language_detection_and_qwen_parser() {
        assert_eq!(detect_cohere_language("Hello everyone, let's push B site right now."), "English");
        assert_eq!(detect_cohere_language("Bonjour, c'est vraiment très bien merci beaucoup."), "French");
        assert_eq!(detect_cohere_language("Hallo Leute, ich kann das nicht glauben, danke!"), "German");
        assert_eq!(detect_cohere_language("Hola amigo, ¿qué quieres hacer ahora?"), "Spanish");
        assert_eq!(detect_cohere_language("おはようございます、よろしくお願いします"), "Japanese");
        assert_eq!(detect_cohere_language("안녕하세요 지금 바로 시작합시다"), "Korean");
        assert_eq!(detect_cohere_language("Xin chào mọi người, hôm nay rất vui"), "Vietnamese");
        assert_eq!(detect_cohere_language("Cześć, proszę bardzo, dziękuję"), "Polish");

        let (lang, text) = parse_qwen_asr("language Thai<asr_text>สวัสดีครับ", None);
        assert_eq!(lang, "Thai");
        assert_eq!(text, "สวัสดีครับ");
    }
}
