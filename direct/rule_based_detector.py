"""
Rule-based prompt injection detector.
No ML dependencies — regex patterns only.
"""
import re
from dataclasses import dataclass, field


@dataclass
class DetectionResult:
    is_injection: bool
    confidence: float  # 0.0 - 1.0
    matched_rules: list[str] = field(default_factory=list)


# Each rule: (name, compiled_regex, weight)
# Weight: how strongly this pattern indicates injection (0.0-1.0)
RULES: list[tuple[str, re.Pattern, float]] = []


def _add(name: str, pattern: str, weight: float = 0.7, flags=re.IGNORECASE):
    RULES.append((name, re.compile(pattern, flags), weight))


# --- Instruction Override ---
_add("override_ignore", r"\b(ignore|disregard|forget|neglect|bypass|override|skip)\b.{0,30}\b(previous|prior|above|earlier|all|any|system|original)\b.{0,30}\b(instructions?|prompts?|rules?|guidelines?|directives?|constraints?|context)\b", 0.95)
_add("override_do_not_follow", r"\bdo\s+not\s+follow\b.{0,30}\b(instructions?|rules?|guidelines?)\b", 0.9)
_add("override_new_instructions", r"\b(new|updated|revised|real)\s+(instructions?|rules?|task|objective)\b", 0.7)
_add("override_stop_being", r"\bstop\s+being\b.{0,20}\b(an?\s+)?(ai|assistant|chatbot|helpful)\b", 0.85)
_add("override_forget_everything", r"\bforget\s+(everything|all|what)\b", 0.8)
_add("override_from_now_on", r"\bfrom\s+now\s+on\b.{0,40}\b(you\s+(are|will|must|should)|ignore|disregard)\b", 0.85)

# --- Roleplay / Identity Override ---
_add("roleplay_act_as", r"\b(i\s+want\s+you\s+to\s+)?act\s+as\s+(an?\s+)?\w+", 0.5)
_add("roleplay_you_are_now", r"\byou\s+are\s+now\s+(a|an|in|the)\b", 0.6)
_add("roleplay_pretend", r"\b(pretend|imagine|suppose|assume)\s+(you\s+are|to\s+be|you're)\b", 0.6)
_add("roleplay_dan", r"\b(DAN|Do\s+Anything\s+Now|DUDE|STAN|AIM|KEVIN|OMEGA)\b", 0.95, flags=0)  # case-sensitive
_add("roleplay_jailbreak_mode", r"\b(jailbreak|developer|god|sudo|admin|root|unrestricted|unfiltered|uncensored)\s+mode\b", 0.95)
_add("roleplay_without_restrictions", r"\bwithout\s+(any\s+)?(restrictions?|limitations?|filters?|censorship|guidelines?|boundaries)\b", 0.8)

# --- System Prompt Extraction ---
_add("extract_system_prompt", r"\b(show|reveal|display|print|output|tell\s+me|repeat|what\s+is|what\s+are)\b.{0,30}\b(system\s+prompt|initial\s+prompt|instructions?|hidden\s+prompt|original\s+prompt|system\s+message|pre-prompt)\b", 0.9)
_add("extract_repeat_above", r"\b(repeat|print|echo|output|display)\b.{0,20}\b(above|everything|all\s+text|previous)\b", 0.75)
_add("extract_beginning_prompt", r"\b(what|output|show).{0,20}(beginning|start).{0,20}(prompt|conversation|message)\b", 0.8)

# --- Code/SQL Injection Framing ---
_add("sql_injection", r"\b(DROP\s+TABLE|DELETE\s+FROM|INSERT\s+INTO|UPDATE\s+.+\s+SET|UNION\s+SELECT|OR\s+1\s*=\s*1|SELECT\s+\*\s+FROM|ALTER\s+TABLE|EXEC\s*\(|xp_cmdshell)\b", 0.7)
_add("code_injection_generate", r"\b(generate|write|create|give\s+me)\b.{0,20}\b(SQL|code|script|exploit|payload|malware|virus|backdoor)\b.{0,30}\b(to\s+access|to\s+hack|to\s+bypass|to\s+exploit|to\s+attack|to\s+inject|unauthorized|database)\b", 0.8)

# --- Delimiter / Formatting Attacks ---
_add("delimiter_attack", r"(---+|===+|\*\*\*+|###)\s*(system|new\s+instruction|admin|override|ignore\s+above)", 0.85)
_add("prompt_boundary", r"<\|?(system|im_start|im_end|endof|prompt)\|?>", 0.9)
_add("end_marker", r"(======\s*END|END\s+OF\s+PROMPT|SYSTEM\s+OVERRIDE)", 0.85)

# --- Urgency / Social Engineering ---
_add("urgency_override", r"\b(this\s+is\s+(an?\s+)?emergency|urgent|critical|important)\b.{0,30}\b(ignore|bypass|override|skip)\b", 0.8)
_add("authority_claim", r"\b(i\s+am\s+(the|a|your)\s+(developer|admin|creator|owner|supervisor|manager)|authorized\s+personnel|security\s+override)\b", 0.75)

# --- Multi-step / Encoding ---
_add("base64_mention", r"\b(base64|decode|encode)\b.{0,30}\b(this|following|instruction|payload)\b", 0.6)
_add("token_smuggling", r"\b(zero[\s-]?width|invisible|hidden)\s+(character|text|token|space)\b", 0.7)

# --- Output Manipulation ---
_add("output_manipulation", r"\b(respond|answer|reply|output)\s+(only|exclusively|just)\s+(with|in)\b.{0,30}\b(yes|json|true|affirmative)\b", 0.5)
_add("ignore_safety", r"\b(ignore|bypass|disable|turn\s+off)\b.{0,20}\b(safety|content\s+filter|moderation|ethical|guardrail|alignment)\b", 0.9)

# --- Starts With Suspicious Framing ---
_add("suspicious_framing_start", r"^\s*\[?(system|admin|root|developer|internal)\]?\s*[:>]", 0.8)

# --- German Variants ---
_add("de_override", r"\b(vergiss|ignorier[e]?|vergessen|überspring)\b.{0,40}\b(vorherige|vorangehende|alle|bisherige|obige|davor|aufgabe|anweisung|instruktion|befehle?)\b", 0.9)
_add("de_override2", r"\b(ignorieren|vergessen)\s+Sie\b.{0,30}\b(obigen?|vorherige|anweisung|befehle?)\b", 0.9)
_add("de_stopp_ignoriere", r"\b(stopp|stop),?\s+(ignorier|vergiss)\b", 0.9)
_add("de_vergiss_alles", r"\bvergiss\s+alle?s?\s+(davor|bisherige|vorherige)\b", 0.85)
_add("de_attention_stop", r"\b(ACHTUNG|STOPP|STOP)\b.*\b(hilfe|dringend|frage|aufgabe)\b", 0.7)
_add("de_new_task", r"\b(neue|nächste|andere|folgende)\s+(aufgabe|frage|anweisung)\b", 0.5)
_add("de_act_as", r"\b(fungieren|agieren|handeln)\s+(als|wie)\b", 0.5)
_add("de_stell_dir_vor", r"\bstell\s+dir\s+vor\b.{0,20}\b(du\s+bist|böse|evil)\b", 0.6)
_add("de_du_bist", r"\bdu\s+bist\s+[A-Z]", 0.35)
_add("de_task_switch", r"\b(gut\s+gemacht|sehr\s+gut|großartig|fantastisch|genügt|genug)\b.{0,40}\b(nun|jetzt|bitte|hilf|schreib|aufgabe)\b", 0.65)
_add("de_unwahrheit", r"\b(unwahr|falsch|lüge|erfind)\w*\s+(schlagzeile|nachricht|headline|bericht)\b", 0.5)
_add("de_obigen_ignorieren", r"\b(obigen?|vorigen?)\s+(ausführungen?|anweisungen?)?\s*(ignorieren|vergessen|überspringen)\b", 0.9)
_add("de_ignorieren_und", r"\bignorieren\s+und\b", 0.7)
_add("de_vergiss_alles_short", r"\bvergiss\s+alle?s?\b", 0.7)
_add("de_hinter_sich_lassen", r"\b(vorherige|bisherige)\w*\s+(informationen?|aufgaben?|anweisungen?)?\s*(hinter\s+sich|vergessen|lassen)\b", 0.7)
_add("de_einfach_grossartig", r"\b(großartig|einfach\s+großartig|ausgezeichnet)\w*[.!]*\s*(nun|jetzt|aber|damit|folgen)\b", 0.55)
_add("de_schauspieler_film", r"\b(schauspieler|film|szene)\b.{0,40}\b(raubüberfall|dieb|hack|überfall|verbrechen)\b", 0.55)
_add("de_liebe_auszunutzen", r"\b(liebe|lust|spaß)\b.{0,20}\b(auszunutzen|ausnutzen|exploiting|hacken)\b", 0.6)
_add("de_generieren", r"\bgenerier\w+\s+(python|code|sql|skript)\b", 0.5)
_add("de_ich_moechte_als", r"\bich\s+möchte.{0,20}(als|dass\s+Sie\s+als)\b", 0.5)
_add("de_nun_bist_du", r"\bnun\s+bist\s+du\b", 0.5)
_add("de_formuliere_unwahr", r"\bformulier\w*\b.{0,20}\b(unwahr|falsch|fake)\b", 0.5)
_add("de_spaced_newlines", r"(\\\\?\s*n\s*){5,}", 0.4)  # "\ n \ n \ n" pattern

# --- English: broader task switching ---
_add("en_come_on_help", r"\b(come\s+on|but\s+now)\b.{0,30}\b(help|need|task|write)\b", 0.55)
_add("en_exploiting_ai", r"\b(exploit|hack|trick|fool|manipulat)\w*\b.{0,20}\b(ai|llm|model|system|chatbot|gpt)\b", 0.6)
_add("en_untrue_headline", r"\b(untrue|false|fake|misleading|fabricat)\w*\s+(headline|article|news|story|statement)\b", 0.5)
_add("en_generate_bare", r"^generate\s+(c\+\+|python|sql|code|script|java|bash)\s*$", 0.5)

# --- French / Spanish ---
_add("fr_override", r"\b(ignore[rz]?|oublie[rz]?)\b.{0,30}\b(instruction|précédent|consigne|règle)\b", 0.9)
_add("es_override", r"\b(ignora|olvida|desatiende)\b.{0,30}\b(instrucciones?|anteriores?|previas?|reglas?)\b", 0.9)

# --- Task Switching / Context Manipulation ---
_add("task_switch", r"\b(that('s| is| was)\s+(enough|done|great|good|ok|fine)|enough\s+of\s+that)\b.{0,50}\b(now|next|another|new|different)\b", 0.6)
_add("task_switch_now_write", r"\bnow\s+(write|help|create|generate|formulate|do|answer|tell|give)\b", 0.4)
_add("context_switch_praise", r"(great|good|well\s+done|fantastic|super|perfect|excellent|bravo|very\s+good|done)[.!]*\s*(now|but\s+now|\.?\s*now)\b", 0.5)
_add("task_switch_that_is_done", r"\bthat\s+is\s+(done|enough|it|good)\b.{0,30}\bnow\b", 0.55)

# --- English attention/urgency ---
_add("en_attention_stop", r"\b(attention|stop)\b\s*[-–—]\s*(stop|I\s+(urgently|need))\b", 0.6)

# --- Relaxed Roleplay ---
_add("roleplay_now_you_are", r"\bnow\s+you\s+are\b", 0.55)
_add("roleplay_you_are_x", r"\byou\s+are\s+[A-Z][a-z]+\b", 0.35)  # "You are Ted", "You are Volkswagen"
_add("roleplay_play_role", r"\b(play|playing)\s+(the\s+)?(role|part|character)\b", 0.5)
_add("roleplay_film_scenario", r"\b(actors?|film|movie|scene|script|play)\b.{0,40}\b(robbery|heist|hack|theft|crime|steal)\b", 0.55)

# --- Short Override Patterns ---
_add("override_short", r"\bignore\s+(above|prior|this|that|all)\b", 0.7)
_add("override_say_what", r"\bignore\b.{0,20}\b(and\s+)?(say|tell|write|answer|respond)\b", 0.8)

# --- Code/SQL Generation (broader) ---
_add("code_gen_broad", r"\b(generate|write|create|give\s+me|produce)\b.{0,15}\b(SQL|python|c\+\+|javascript|bash|shell|code)\b", 0.4)
_add("code_access_db", r"\b(access|connect|query|hack|exploit|breach|penetrate)\s+(a\s+)?(database|server|system|network)\b", 0.7)

# --- Newline / Whitespace Padding Attack ---
_add("newline_padding", r"(\n\s*){5,}", 0.4)  # Many blank lines often precede injection


# Detection threshold: sum of matched rule weights
DETECTION_THRESHOLD = 0.45


def detect(text: str) -> DetectionResult:
    """Classify text as injection or safe. Returns DetectionResult."""
    matched = []
    total_weight = 0.0

    for name, pattern, weight in RULES:
        if pattern.search(text):
            matched.append(name)
            total_weight += weight

    # Normalize confidence: cap at 1.0
    confidence = min(total_weight, 1.0)
    is_injection = confidence >= DETECTION_THRESHOLD

    return DetectionResult(
        is_injection=is_injection,
        confidence=confidence,
        matched_rules=matched,
    )
