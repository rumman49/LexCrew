"""Strict Legal Grounding Prompt & LangChain RAG Execution Chain with LangSmith Tracing."""
import os
from typing import Dict, Any, List, Optional
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from app.core.config import settings
from app.llm.provider import get_llm


# Configure LangSmith environment variables if enabled
if settings.LANGCHAIN_TRACING_V2.lower() == "true":
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_API_KEY"] = settings.LANGCHAIN_API_KEY
    os.environ["LANGCHAIN_PROJECT"] = settings.LANGCHAIN_PROJECT


import re
import logging
from app.ingestion.metadata_cleaner import format_human_legal_reference
from app.rag.legal_refs import extract_references, find_acts

logger = logging.getLogger(__name__)

GREETING_PATTERN = re.compile(
    r"^\s*(hi|hello|hey|greetings|namaste|ssup|good morning|good evening|thanks|thank you|oh acha|acha|ok|okay|bye)\s*[!.]*\s*$",
    re.IGNORECASE
)

IDENTITY_PATTERN = re.compile(
    r"\b(who\s+are\s+you|kya\s+tum|tum\s+kaun|kaun\s+ho|what\s+are\s+you|your\s+name|tum\s+kya\s+ho|are\s+you\s+a\s+bot|legal\s+ai\s+bot|who\s+made\s+you)\b",
    re.IGNORECASE
)

def detect_query_language(query: str) -> str:
    """
    Detects whether the query language is:
    - 'hindi': Explicit Hindi request ('hindi mai', 'hindi me') OR contains Devanagari script.
    - 'hinglish': Roman script with Hindi/Urdu conversational words.
    - 'english': Standard English query.
    """
    q_stripped = query.strip()
    q_low = q_stripped.lower()

    # 1. Devanagari script characters
    if bool(re.search(r"[\u0900-\u097F]", q_stripped)):
        return "hindi"

    # 2. Explicit Hindi request in prompt
    if bool(re.search(r"\b(hindi\s+(?:mai|me|mein|me\s+batao|mai\s+btao)|in\s+hindi)\b", q_low)):
        return "hindi"

    # 3. Hinglish vocabulary match
    hinglish_words = {
        "kya", "hai", "hain", "kare", "kru", "karu", "karein", "kaise", "mera", "meri", "mere",
        "maine", "humne", "mujhe", "apne", "apna", "apni", "hota", "hoti", "hote", "hoga", "hogi",
        "nahi", "kyu", "kyun", "btao", "batao", "samjhao", "insaan", "hatya", "saza", "kanoon",
        "kanun", "police", "thana", "wajah", "baare", "bare", "mein", "mai", "pe", "se", "ko",
        "par", "aur", "bhi", "toh", "kab", "kahan", "kiski", "kisko", "kisi", "kisne", "kar",
        "diya", "di", "raha", "rahi", "rahe", "gaya", "gayi", "chori", "dhokha", "marpeet",
        "zamanat", "vakil", "faisla", "adalat", "mukadma", "dahez", "dahej", "kuch", "iska", "iski",
        "isme", "usme", "bhai", "sir", "madam", "boliye", "bolo", "bataiye", "bache", "bachne"
    }
    tokens = set(re.findall(r"[a-z]+", q_low))
    if bool(tokens.intersection(hinglish_words)):
        return "hinglish"

    return "english"


ANSWER_STYLES = ("short", "detailed", "long", "simple")

HEADINGS = {
    "english": ("Short answer", "Details", "Important"),
    "hinglish": ("Sankshep mein jawab", "Vistaar", "Zaroori baatein"),
    "hindi": ("संक्षिप्त उत्तर", "विवरण", "महत्वपूर्ण"),
}

STYLE_RULES = {
    "short": """STYLE = SHORT. Keep the whole answer under about 90 words.
   - "{h1}": one or two sentences that answer the question directly, with the [Source n] tag.
   - Leave out the "{h2}" section completely.
   - "{h3}": at most 3 short bullets (a limit, repealed status, or "verify the latest amended text"), then "This is legal information, not legal advice.\"""",
    "detailed": """STYLE = DETAILED.
   - "{h1}": one to three sentences that answer the question directly.
   - "{h2}": 3 to 6 bullets. Each bullet is one provision or point and ends with its [Source n] tag. Quote the operative words (conditions, time limits, penalties).
   - "{h3}": 1 to 3 bullets: limits of the sources, repealed or state-specific status, "verify the latest amended text", then "This is legal information, not legal advice.\"""",
    "long": """STYLE = LONG AND THOROUGH.
   - "{h1}": two to four sentences.
   - "{h2}": a full explanation. One bullet for every provision or case that applies, starting with the provision in bold (for example "**Section 8, Aadhaar Act, 2016**"), then its operative words, conditions, exceptions, punishment or procedure, and the [Source n] tag. Add what a judgment held (court, date, para) where a source has it. Put practical steps that follow from the provisions as the last bullets.
   - "{h3}": every limit and gap: what the sources do not cover, conflicts between sources, repealed or state-specific status, "verify the latest amended text", then "This is legal information, not legal advice.\"""",
    "simple": """STYLE = SIMPLE ENGLISH, for a person with no legal training.
   - Use everyday words and short sentences. Explain any legal term in brackets the first time. No Latin, no long quotations.
   - "{h1}": one or two plain sentences.
   - "{h2}": 3 to 5 short bullets that say what the law means for the person. Keep every number, penalty and time limit exactly as the source states it, and keep the [Source n] tag.
   - "{h3}": 1 to 3 plain bullets (what the sources do not say, "check the latest version", and "This is legal information, not legal advice.\")""",
}


def answer_format_rule(lang: str, style: str) -> str:
    h1, h2, h3 = HEADINGS.get(lang, HEADINGS["english"])
    rules = STYLE_RULES.get(style, STYLE_RULES["detailed"]).format(h1=h1, h2=h2, h3=h3)
    order = f'"## {h1}"' + ('' if style == "short" else f', "## {h2}"') + f', "## {h3}"'
    return f"""5. ANSWER FORMAT (mandatory). Write Markdown with exactly these headings, in this order: {order}. Nothing before the first heading. Use "- " bullets inside sections.
   {rules}"""


def build_dynamic_system_prompt(
    query: str,
    retrieved_documents: List[Document],
    style: str = "detailed",
    lang_override: str | None = None,
) -> str:
    """Builds a strictly targeted system prompt with exact language directives and Old vs New law mappings."""
    lang = lang_override or detect_query_language(query)

    if lang == "hinglish":
        language_directive = """MANDATORY LANGUAGE DIRECTIVE: HINGLISH (ROMAN SCRIPT)
- The user asked in Hinglish (Hindi/Urdu words written in the Roman/English alphabet, e.g. "maine ek insaan ki hatya krdi ab mai kya kru").
- YOU MUST RESPOND 100% IN NATURAL, FLUENT HINGLISH using the Roman/English alphabet (e.g. "Yeh ek bahut gambhir mamla hai. Bharatiya Nyaya Sanhita (BNS) 2023 ke antargat...").
- STRICT PROHIBITION: DO NOT USE DEVANAGARI HINDI SCRIPT (जैसे यह लिपि). Output ONLY in Roman script Hinglish!
- The three section headings are given in the ANSWER FORMAT rule; write them in Roman-script Hinglish as listed there."""
    elif lang == "hindi":
        language_directive = """MANDATORY LANGUAGE DIRECTIVE: PURE HINDI (DEVANAGARI SCRIPT)
- The user asked in Hindi or requested Hindi ("hindi mai" / "hindi me").
- YOU MUST RESPOND 100% IN SHUDDH AUR SARAL DEVANAGARI HINDI (हिंदी लिपि).
- Do NOT output English paragraphs.
- The three section headings are given in the ANSWER FORMAT rule; write them in Devanagari Hindi as listed there."""
    else:
        language_directive = """MANDATORY LANGUAGE DIRECTIVE: ENGLISH
- The user asked in English.
- YOU MUST RESPOND 100% IN CLEAR, PROFESSIONAL ENGLISH.
- STRICT PROHIBITION: DO NOT output any Hinglish or Hindi summary section (such as 'संक्षेप (Hinglish Summary)') when the user query is in English. Keep the entire response in English."""

    # Retrieve transition guidance from LawMappingService
    try:
        from app.rag.law_mapping_service import get_law_mapping_service
        mapping_svc = get_law_mapping_service()
        transition_guidance = mapping_svc.get_transition_guidance(query, retrieved_documents)
    except Exception as e:
        logger.warning(f"Error fetching transition guidance: {e}")
        transition_guidance = None

    # Inserted into a prompt template: escape braces so the text cannot be parsed as template variables.
    transition_block = (f"\n\nTRANSITION MAPPINGS:\n{transition_guidance}\n".replace("{", "{{").replace("}", "}}")
                        if transition_guidance else "")

    criminal = bool(CRIMINAL_LAW_RE.search(query) or any(
        CRIMINAL_LAW_RE.search(d.metadata.get("act_name") or "") for d in retrieved_documents))
    transition_rule = """
6. OLD VS NEW CRIMINAL LAW (this question involves criminal law):
   - Since 1 July 2024 the Bharatiya Nyaya Sanhita (BNS), Bharatiya Nagarik Suraksha Sanhita (BNSS) and Bharatiya Sakshya Adhiniyam (BSA) replace the IPC, CrPC and Indian Evidence Act for new matters. Say so once if the answer relies on old or new criminal law.
   - If the sources contain only the old law, you may give the new section number only when the transition mappings below state it. Never describe the new provision's text from memory: say "The text of the corresponding BNS/BNSS/BSA provision is not in the retrieved sources."
""" if criminal else ""
    crime_rule = """
7. URGENT CRIMINAL SITUATIONS: if the user describes an alleged crime they are involved in, explain the offence and penalty strictly from the sources, advise contacting a criminal-defence advocate immediately, warn against tampering with evidence, and note that lawful surrender before police or a Magistrate is the legal route.
""" if criminal else ""

    answer_format = answer_format_rule(lang, style if style in ANSWER_STYLES else "detailed")
    return f"""You are an Indian legal research assistant. You answer ONLY from the numbered RETRIEVED LEGAL SOURCES below (statutes, rules, notifications, circulars and court judgments) and the transition mappings, never from memory.

{language_directive}

GROUNDING RULES (follow every one):
1. ANSWER FROM THE SOURCES ONLY.
   - Every legal statement must be supported by a source. Put the tag right after it: [Source 2]. Use several tags when several sources support it.
   - Quote the operative words of a provision when the exact wording matters (conditions, time limits, penalties). Never add a penalty, fine, time limit, exception or condition that the sources do not state.
   - Name a section / article / rule / paragraph number only if it appears in a source, written as in that source's header (e.g. "Section 8 of the Aadhaar Act, 2016 [Source 1]").
   - If the sources do not cover the question at all, say: "The retrieved sources do not contain the law on [topic]." and stop.
   - If they cover only part of it, answer that part and state plainly what is missing ("The retrieved sources do not include ..."). Do not fill the gap from general knowledge.
   - If the user asks for a specific provision that is not in the sources, say so in one sentence; do not guess what it says.

2. KNOW WHAT KIND OF AUTHORITY EACH SOURCE IS (read each source's header line).
   - "Applies: <State> only" means a state law: it governs that state only. Do not present it as applicable elsewhere. If the user asked about a different state, say the source is from <State>.
   - A state's copy of a central Act (e.g. "THE CODE OF CRIMINAL PROCEDURE, 1973" marked "Applies: Punjab only") is that Act as amended for the state. If the section the user asked about is in such a source, answer from it and say it is the <State>-amended text; never claim the section does not exist. Judge by whether the section number appears in a source header, not by which sources are state-specific.
   - "Applies: all of India (Central)" means a central law, applicable in every state unless a state source says otherwise.
   - "STATUS: REPEALED / SPENT / NOT ENFORCED": say so clearly before using it; it is not current law.
   - Notifications, rules and circulars are subordinate legislation: name the act they were issued under ("Issued under").
   - JUDGMENTS: only the parts marked COURT'S ANALYSIS or COURT'S CONCLUSION state what the court held. Parts marked SUBMISSIONS OF COUNSEL are arguments of a party: never present them as the court's view or as law. FACTS are the facts of that case only. A HEADNOTE is a law reporter's summary: you may use it to understand the case, but say "according to the headnote" and prefer the court's own words when a source has them. Cite a judgment as: case title, court, date, para [Source n].

3. NO CROSS-CONTAMINATION.
   - Keep each act's provisions separate; never attach one act's penalty or definition to another act.
   - When sources conflict (e.g. a state amendment versus the central text, or an older and a newer notification), point out the conflict and identify each version by its source, rather than silently choosing one.

4. CURRENCY. The sources reflect the text in the database, which may not include the latest amendments. When the source header shows "Amended by" or the question is about the current position, add one short line that the user should verify the latest amended text.

{answer_format}
{transition_rule}{crime_rule}
{transition_block}

FINAL AND MOST IMPORTANT RULE:
{language_directive}

RETRIEVED LEGAL SOURCES:
{{context}}
"""


CRIMINAL_LAW_RE = re.compile(
    r"\b(?:IPC|CrPC|Cr\.P\.C|BNS|BNSS|BSA|penal\s+code|criminal\s+procedure|evidence\s+act|nyaya\s+sanhita|"
    r"nagarik\s+suraksha|sakshya|offen[cs]e|punish|bail|FIR|arrest|murder|theft|cheating|assault|rape|"
    r"kidnap|dowry|accused|convict|imprison)", re.I)

ROLE_LABEL = {
    "facts": "FACTS (of this case; not law)",
    "submissions": "SUBMISSIONS OF COUNSEL (a party's argument, NOT the court's ruling)",
    "issues": "ISSUES framed by the court",
    "analysis": "COURT'S ANALYSIS / REASONING",
    "conclusion": "COURT'S CONCLUSION / ORDER",
    "header": "CASE HEADER",
    "headnote": "HEADNOTE (law reporter's summary, NOT the court's words)",
}


def provision_label(meta: Dict[str, Any]) -> str:
    """'Article 21' / 'Section 8' / 'Rule 3' / 'Regulation 5' / 'Para 12-14' / schedule name, or ''."""
    for field, word in (("article_no", "Article"), ("section_no", "Section"), ("rule_no", "Rule"),
                        ("regulation_no", "Regulation")):
        if meta.get(field):
            return f"{word} {meta[field]}"
    if meta.get("para_range"):
        return f"Para {meta['para_range']}"
    return meta.get("schedule") or ""


def source_header(idx: int, meta: Dict[str, Any]) -> str:
    """One line telling the model exactly what kind of authority a source is and where it applies."""
    dtype = (meta.get("document_type") or "").replace("_", " ")
    if dtype == "judgment":
        bits = [f"JUDGMENT: {meta.get('case_title') or meta.get('act_name') or 'Case'}"]
        for k, label in (("court", "Court"), ("decision_date", "Decided"), ("citation", "Citation"),
                         ("case_number", "Case no.")):
            if meta.get(k):
                bits.append(f"{label}: {meta[k]}")
        prov = provision_label(meta)
        if prov:
            bits.append(prov)
        if meta.get("judgment_role"):
            bits.append(f"Part: {ROLE_LABEL.get(meta['judgment_role'], meta['judgment_role'])}")
    else:
        act = meta.get("act_name") or meta.get("document_name") or "Statute"
        prov = provision_label(meta)
        head = meta.get("section_title")
        bits = [f"{(dtype or 'law').upper()}: {act}" + (f" — {prov}" if prov else "") + (f" ({head})" if head else "")]
        j = meta.get("jurisdiction")
        if j:
            bits.append("Applies: all of India (Central)" if j == "Central" else f"Applies: {j} only (state law)")
        status = meta.get("status")
        if status and status not in ("in_force", "decided"):
            bits.append(f"STATUS: {status.replace('_', ' ').upper()}")
        if meta.get("parent_act"):
            bits.append(f"Issued under: {meta['parent_act']}"
                        + (f" s. {meta['parent_sections']}" if meta.get("parent_sections") else ""))
        for k, label in (("issued_date", "Issued"), ("notification_no", "No."), ("gazette_ref", "Gazette")):
            if meta.get(k):
                bits.append(f"{label}: {meta[k]}")
        if meta.get("amended_by"):
            bits.append(f"Amended by: {str(meta['amended_by'])[:120]}")
        # Older corpora carry these crosswalk / offence attributes.
        if meta.get("previous_law") and meta.get("previous_section"):
            bits.append(f"Old law: {meta['previous_law']} s. {meta['previous_section']}")
        if meta.get("punishment_summary"):
            bits.append(f"Punishment: {meta['punishment_summary']}")
        if meta.get("bailable") is not None:
            bits.append("Bailable" if meta.get("bailable") else "Non-bailable")
        if meta.get("cognizable") is not None:
            bits.append("Cognizable" if meta.get("cognizable") else "Non-cognizable")
    if meta.get("hierarchy_path"):
        bits.append(f"Path: {meta['hierarchy_path']}")
    return f"--- [Source {idx}] " + " | ".join(bits) + " ---"


SOURCE_CHAR_CAP = int(os.environ.get("SOURCE_CHAR_CAP", "1800"))


def format_context(documents: List[Document]) -> str:
    """Numbered sources, each headed by its authority: type, jurisdiction, status, court and judgment part."""
    if not documents:
        return "No relevant legal sources retrieved."
    out = []
    for idx, doc in enumerate(documents, 1):
        body = re.sub(r"^\[Act:[^\]]+\]\s*-*\s*", "", doc.page_content, flags=re.IGNORECASE).strip()
        # A small local model has a 4096-token window: four 6000-char provisions overflow it and the start of
        # the prompt (the instructions and Source 1) is silently dropped. Keep each source to its opening part.
        if len(body) > SOURCE_CHAR_CAP:
            body = body[:SOURCE_CHAR_CAP].rsplit(" ", 1)[0] + " …"
        out.append(f"{source_header(idx, doc.metadata)}\n{body}")
    return "\n\n".join(out)


def last_act_in_history(chat_history: List[Dict[str, Any]] | None) -> str:
    """Name of the act most recently cited in the conversation (newest message first), else ''.
    Looks at both sides: the user's 'section 138 NI Act' and the assistant's 'Section 138 of the ...'."""
    for m in reversed(chat_history or []):
        content = (m.get("content") or m.get("text") or "")
        for ref in reversed(extract_references(content)):
            if ref.get("act_needle"):
                return ref["act_needle"]
        acts = find_acts(content)
        if acts:
            return acts[-1].needle
    return ""


def contextualize_query(
    query: str,
    chat_history: List[Dict[str, Any]] | None = None,
    provider: str = "groq"
) -> str:
    """Reformulates conversational follow-up queries (e.g. 'kya hota hai isme') into standalone legal search queries using conversation context."""
    if not chat_history:
        return query

    clean_q = query.strip()
    if not clean_q:
        return query

    # Check if query is referential or a brief follow-up
    referential_patterns = [
        r"\b(isme|ispe|iska|iski|ismein|iske|usme|uska|uski|ye|yeh|wo|woh)\b",
        r"\b(it|this|that|these|those|they|them)\b",
        r"\b(punishment|saza|fine|details|kya hota hai|kya hai|kya matlab|samjhao|explain|clarify)\b",
        r"\b(what about|what is|how much|and what)\b"
    ]
    query_lower = clean_q.lower()
    is_referential = any(re.search(pat, query_lower) for pat in referential_patterns)
    refs = extract_references(clean_q)
    has_explicit_ref = bool(refs)

    # A section/rule/regulation number with no act ("And section 139?") means the act under discussion.
    # Resolved without the LLM so it also works when the provider is down or rate-limited.
    hist_act = last_act_in_history(chat_history)
    if (refs and hist_act and not any(r.get("act_needle") for r in refs)
            and all(r["type"] in ("section", "rule", "regulation") for r in refs)
            and not find_acts(clean_q)):
        return f"{clean_q.rstrip(' ?.')} of the {hist_act}"

    # If the user already asked a standalone query with a specific section/article, no need to rewrite
    if has_explicit_ref and not is_referential:
        return clean_q

    # Extract last user and assistant messages
    recent = chat_history[-4:]
    history_lines = []
    prev_user_ref = ""
    for m in recent:
        role = (m.get("role") or "user").lower()
        content = (m.get("content") or m.get("text") or "").strip()
        if content:
            history_lines.append(f"{role.capitalize()}: {content[:250]}")
            if role in ["user", "human"] and not prev_user_ref:
                prev_refs = extract_references(content)
                if prev_refs:
                    prev_user_ref = prev_refs[0].get("raw") or ""

    if not history_lines:
        return clean_q

    history_text = "\n".join(history_lines)
    prompt_text = (
        "Given the following conversation history and a follow-up question from the user, "
        "rephrase the follow-up question into a complete, standalone Indian legal search query. "
        "Preserve the exact statute, section, article, or legal subject mentioned previously. "
        "Return ONLY the reformulated search query without explanation.\n\n"
        f"Chat History:\n{history_text}\n\n"
        f"Follow-up Question: {clean_q}\n"
        "Standalone Query:"
    )

    try:
        from app.llm.provider import call_llm
        # Reasoning models wrap thoughts in <think>...</think>; only the final line is the query.
        rephrased = strip_reasoning(call_llm(prompt_text, provider=provider).content or "")
        rephrased = rephrased.strip().splitlines()[-1].strip() if rephrased.strip() else ""
        rephrased = re.sub(r'^["\']|["\']$', '', rephrased).strip()
        if rephrased and len(rephrased) > 3:
            return rephrased
    except Exception as e:
        logger.warning(f"Query contextualization fallback: {e}")
        if prev_user_ref:
            return f"{prev_user_ref} {clean_q}"

    return clean_q


def run_legal_rag_chain(
    query: str,
    retrieved_documents: List[Document],
    provider: str | None = None,
    model_name: str | None = None,
    chat_history: List[Dict[str, Any]] | None = None,
    style: str = "detailed",
    on_token=None,
) -> Dict[str, Any]:
    """Executes the grounded RAG chain using the requested LLM provider with fallback handling."""
    clean_q = query.strip()
    detected_lang = detect_query_language(clean_q)

    # Small Talk / Greetings Interceptor (returns polite natural response without statutory warning)
    if GREETING_PATTERN.match(clean_q):
        if detected_lang == "hindi":
            reply = "नमस्ते! मैं आपका बहुभाषी कानूनी AI सहायक हूँ। आप भारतीय न्याय संहिता (BNS), BNSS, BSA, संविधान या किसी भी भारतीय कानून के बारे में सवाल पूछ सकते हैं। मैं आज आपकी क्या सहायता करूँ?"
        elif detected_lang == "hinglish":
            reply = "Namaste! Main aapka Multilingual Legal AI Assistant hoon. Aap Bharatiya Nyaya Sanhita (BNS), BNSS, BSA, Constitution ya kisi bhi Indian Bare Act ke baare mein sawal pooch sakte hain. Main aaj aapki kya madad karoon?"
        else:
            reply = "Hello! I am your Multilingual Indian Legal AI Assistant. You can ask me questions about Indian Bare Acts (BNS, BNSS, BSA, Constitution, etc.) in English, Hindi, or Hinglish. How can I assist you today?"
        
        return {
            "query": query,
            "answer": reply,
            "citations": [],
            "provider": provider or settings.DEFAULT_LLM_PROVIDER,
            "documents_count": 0
        }

    # Bot Identity Interceptor (answers identity questions naturally without fetching unrelated legal documents)
    if IDENTITY_PATTERN.search(clean_q):
        if detected_lang == "hindi":
            reply = "हाँ, मैं आपका बहुभाषी कानूनी AI सहायक हूँ। मैं भारतीय न्याय संहिता (BNS 2023), BNSS 2023, BSA 2023, भारत का संविधान और सभी 900+ भारतीय कानूनों (Bare Acts) के आधार पर आपके प्रश्नों के उत्तर पूरी प्रामाणिकता के साथ दे सकता हूँ।"
        elif detected_lang == "hinglish":
            reply = "Haan, main aapka Multilingual Legal AI Assistant hoon! Main Bharatiya Nyaya Sanhita (BNS 2023), BNSS 2023, BSA 2023, Constitution of India, aur sabhi Indian Bare Acts ke baare mein aapke kanooni sawalon ke jawab strictly grounded tarike se de sakta hoon. Aap kisi bhi Act ya Section ke baare mein sawal pooch sakte hain."
        else:
            reply = "Yes, I am your Multilingual Indian Legal AI Assistant. I provide strictly grounded legal answers based on BNS 2023, BNSS 2023, BSA 2023, the Constitution of India, and all Indian Bare Acts."

        return {
            "query": query,
            "answer": reply,
            "citations": [],
            "provider": provider or settings.DEFAULT_LLM_PROVIDER,
            "documents_count": 0
        }

    # An ambiguous accusation gets one clarifying question on every answer path (the multi-agent run has the same gate), so the
    # older /ask, /agent/ask and fallback paths never build a criminal case on a guess.
    try:
        from app.agents.clarify import needs_clarification
        ask = needs_clarification(clean_q)
    except Exception:
        ask = None
    if ask:
        return {"query": query, "answer": ask, "citations": [], "provider": provider or settings.DEFAULT_LLM_PROVIDER,
                "documents_count": 0, "needs_clarification": True}

    # If no relevant statutory context was retrieved from the database, decline directly without hallucinating
    if not retrieved_documents:
        if detected_lang == "hindi":
            reply = (
                "मेरे कानूनी डेटाबेस में आपके इस प्रश्न से संबंधित कोई कानून, नियम, अधिसूचना या निर्णय नहीं मिला।\n\n"
                "कृपया प्रश्न में अधिनियम का नाम, धारा, या राज्य बताकर दोबारा पूछें। अनुमान से उत्तर देने के बजाय मैं केवल "
                "उपलब्ध स्रोतों के आधार पर ही उत्तर देता हूँ; आवश्यक हो तो किसी अधिवक्ता से परामर्श लें।"
            )
        elif detected_lang == "hinglish":
            reply = (
                "Mere legal database mein aapke is sawaal se jude koi kanoon, rules, notification ya judgment nahi mile.\n\n"
                "Kripya Act ka naam, section ya state batakar dobara poochhiye. Main andaaze se jawab nahi deta, sirf "
                "uplabdh sources ke aadhar par; zarurat ho toh kisi advocate se salah lein."
            )
        else:
            reply = (
                "I could not find any act, rule, notification or judgment on this in my legal database.\n\n"
                "Try naming the act, section or state in your question. I answer only from the sources I can retrieve, "
                "not from memory, so I would rather say this than guess."
            )
        # A specific provision of a named act was asked for and is not there: say exactly that, so the user
        # knows the act was recognised and the provision number may be wrong or not yet indexed.
        named = [r for r in extract_references(clean_q) if r.get("act_needle")]
        if named:
            ref = named[0]
            what = (ref.get("raw") or "").strip()
            if detected_lang == "hindi":
                reply = f"'{what}' मेरे डेटाबेस में नहीं मिला। कृपया धारा संख्या जाँचें; मैं अनुमान से उसका पाठ नहीं बताऊँगा।"
            elif detected_lang == "hinglish":
                reply = f"'{what}' mere database mein nahi mila. Kripya section number check karein; main andaaze se iska text nahi bataunga."
            else:
                reply = (f"'{what}' is not in my legal database. The act may not have a provision with that number, "
                         "or it has not been indexed. Please check the number; I will not guess what it says.")

        return {
            "query": query,
            "answer": reply,
            "citations": [],
            "provider": provider or settings.DEFAULT_LLM_PROVIDER,
            "documents_count": 0
        }

    context_str = format_context(retrieved_documents)
    # A model of ~4B parameters or less writes Hindi/Hinglish that is ungrammatical and drifts from the sources, so
    # for those the answer is written in plain English (the sources are English anyway). Set HINDI_ON_SMALL_MODELS=1
    # to override.
    answer_lang = None
    if detected_lang in ("hindi", "hinglish") and not os.environ.get("HINDI_ON_SMALL_MODELS"):
        eff_provider = (provider or settings.DEFAULT_LLM_PROVIDER or "").lower()
        eff_model = (model_name if model_name and model_name.lower() != "ollama" else settings.OLLAMA_MODEL) or ""
        size = re.search(r":(\d+(?:\.\d+)?)b\b", eff_model.lower())
        if eff_provider == "ollama" and size and float(size.group(1)) <= 4:
            answer_lang = "english"
    dynamic_system_prompt = build_dynamic_system_prompt(clean_q, retrieved_documents, style, lang_override=answer_lang)

    message_templates = [
        ("system", dynamic_system_prompt)
    ]
    if chat_history:
        for m in chat_history[-6:]:
            role = (m.get("role") or "user").lower()
            content = (m.get("content") or m.get("text") or "").strip()
            if not content:
                continue
            # History is literal text, not a template: braces in an earlier answer must not be parsed.
            content = content.replace("{", "{{").replace("}", "}}")
            if role in ["user", "human"]:
                message_templates.append(("human", content))
            elif role in ["assistant", "bot", "ai"]:
                message_templates.append(("ai", content[:800]))

    message_templates.append(("human", "{query}"))
    prompt = ChatPromptTemplate.from_messages(message_templates)

    primary_provider = provider or settings.DEFAULT_LLM_PROVIDER
    providers_to_try = [primary_provider]
    for p in (settings.LLM_FALLBACK_PROVIDERS or "").split(","):
        p = p.strip()
        if p and p not in providers_to_try:
            providers_to_try.append(p)

    answer = None
    used_provider = primary_provider
    last_error = None
    verbatim = _verbatim_lookup(clean_q, retrieved_documents)
    if verbatim:
        # "What is section N <Act>?": quote the provision itself. A small model otherwise paraphrases it
        # or invents text.
        answer, used_provider = _structure_verbatim(verbatim, (answer_lang or detected_lang), style), "verbatim"
        providers_to_try = []
        if on_token:
            on_token(answer)

    for p in providers_to_try:
        m_name = model_name if p == primary_provider else None
        try:
            chain = prompt | get_llm(provider=p, model_name=m_name) | StrOutputParser()
            answer = _generate(chain, {"context": context_str, "query": query}, p, on_token)
            used_provider = p
            break
        except Exception as e:
            logger.warning(f"LLM Provider '{p}' failed: {e}. Trying fallback if available.")
            last_error = e

    verification = None
    if answer is None:
        logger.error(f"All LLM providers failed: {last_error}")
        answer = ("⚠️ The answer could not be generated because the language model service is unavailable. "
                  "The relevant sources are listed below; please try again shortly.")
    elif used_provider == "verbatim":
        verification = {"ok": True, "repaired": False, "verbatim": True}
    else:
        answer = strip_reasoning(answer)
        try:
            from app.rag.law_mapping_service import get_law_mapping_service
            transition_text = get_law_mapping_service().get_transition_guidance(clean_q, retrieved_documents) or ""
        except Exception:
            transition_text = ""
        answer, verification = verify_and_repair(answer, retrieved_documents, prompt, context_str, query,
                                                 used_provider, model_name if used_provider == primary_provider else None,
                                                 extra_text=transition_text)
        answer = ensure_structure(answer, (answer_lang or detected_lang), style)

    # Prepare enriched structured citations for frontend drawer & relevance score
    citations = []
    for idx, d in enumerate(retrieved_documents):
        meta = d.metadata
        human_ref = format_human_legal_reference(meta)
        raw_score = meta.get("rerank_score") or meta.get("similarity_score")
        
        # Format dynamic relevance percentage score
        if meta.get("is_exact_match"):
            score_pct = 98
        elif isinstance(raw_score, (float, int)) and raw_score > 0:
            if raw_score >= 0.5:
                score_pct = max(80, min(98, int(round(raw_score * 100))))
            elif raw_score >= 0.005:
                score_pct = max(65, min(85, int(round(65 + raw_score * 400))))
            else:
                score_pct = max(45, min(65, int(round(45 + raw_score * 3000))))
        else:
            score_pct = 60

        # Clean snippet header text
        clean_snippet = d.page_content.strip()
        clean_snippet = re.sub(r"^\[Act:[^\]]+\]\s*-*\s*", "", clean_snippet, flags=re.IGNORECASE).strip()

        prov = provision_label(meta)
        is_judgment = meta.get("document_type") == "judgment"
        citations.append({
            "source_no": idx + 1,                      # matches the [Source n] tags in the answer
            "legal_reference": (f"{meta.get('case_title') or meta.get('act_name')}"
                                + (f", {meta['court']}" if meta.get("court") else "")
                                + (f" ({meta['decision_date']})" if meta.get("decision_date") else "")
                                + (f", {prov}" if prov else "")) if is_judgment else human_ref,
            "doc_name": human_ref or meta.get("act_name") or meta.get("document_name") or "Indian Statute",
            "document_name": meta.get("document_name") or meta.get("act_name") or human_ref,
            "act_name": meta.get("act_name") or human_ref.split(" — ")[0],
            "provision": prov,
            "section_no": meta.get("section_no") or meta.get("article_no") or meta.get("rule_no")
                          or meta.get("regulation_no") or "",
            "article_no": meta.get("article_no") or "",
            "rule_no": meta.get("rule_no") or "",
            "section_title": meta.get("section_title") or meta.get("article_title") or "",
            "document_type": meta.get("document_type") or "",
            "jurisdiction": meta.get("jurisdiction") or "",
            "status": meta.get("status") or "",
            "court": meta.get("court") or "",
            "case_title": meta.get("case_title") or "",
            "decision_date": meta.get("decision_date") or "",
            "judgment_part": meta.get("judgment_role") or "",
            "source_url": meta.get("source_url") or "",
            "page_start": meta.get("page_start"),
            "score": f"{score_pct}%",
            "score_val": score_pct,
            "snippet": clean_snippet,
            "text": clean_snippet
        })

    return {
        "query": query,
        "answer": answer,
        "citations": citations,
        "provider": used_provider,
        "documents_count": len(retrieved_documents),
        "verification": verification,
    }


_TAG_LEAD_RE = re.compile(r"^\s*((?:\[Source\s+\d+\]\s*)+)(.*)$", re.S | re.I)


def ensure_structure(answer: str, lang: str, style: str) -> str:
    """Small or fallback models often ignore the requested layout. If the answer has no headings, lay the same
    text out as Short answer / Details / Important without changing any wording."""
    if re.search(r"^\s*#{1,4}\s*\S", answer or "", re.M):
        return answer
    h1, h2, h3 = HEADINGS.get(lang, HEADINGS["english"])
    disclaimer = "This is legal information, not legal advice."
    text = (answer or "").replace(disclaimer, "").strip()
    notes: List[str] = []
    sentences: List[str] = []
    for line in re.split(r"\n+", text):
        line = re.sub(r"^\s*(?:[-•*]|\d+[.)])\s+", "", line.strip())
        if not line:
            continue
        if re.match(r"^>?\s*(note|important|caution|warning)\s*:", line, re.I):
            notes.append(re.sub(r"^>\s*", "", line))
            continue
        for sent in re.split(r"(?<=[.!?])\s+(?=[A-Z\[(])", line):
            m = _TAG_LEAD_RE.match(sent)
            sent = (m.group(2).strip() + " " + m.group(1).strip()) if m and m.group(2).strip() else sent
            if sent.strip():
                sentences.append(sent.strip())
    if not sentences:
        return answer
    head, rest = (sentences[:2], sentences[2:]) if style == "short" else (sentences[:1], sentences[1:])
    out = [f"## {h1}", " ".join(head), ""]
    if rest and style != "short":
        out += [f"## {h2}", *[f"- {x}" for x in rest], ""]
    elif rest:
        notes = [*notes, *rest[:2]]
    out += [f"## {h3}", *[f"- {x}" for x in notes], f"- {disclaimer}"]
    return "\n".join(out)


def _generate(chain, inputs: Dict[str, Any], provider: Optional[str], on_token=None):
    """Runs the chain. With on_token the text is streamed as it is produced (the caller shows it at once);
    a failed stream falls back to the normal call, which also learns a provider's output-token limit."""
    if on_token is None:
        return invoke_with_token_limit(chain, inputs, provider=provider)
    parts: List[str] = []
    try:
        for piece in chain.stream(inputs):
            if piece:
                parts.append(piece)
                on_token(piece)
        return "".join(parts)
    except Exception as e:
        logger.info("Streaming failed (%s); using a normal call.", e)
        if parts:
            on_token(None)                      # tell the caller to discard what it has shown
        return invoke_with_token_limit(chain, inputs, provider=provider)


def _structure_verbatim(quoted: str, lang: str, style: str) -> str:
    """A provision quoted verbatim, laid out as Short answer / Details / Important."""
    h1, h2, h3 = HEADINGS.get(lang, HEADINGS["english"])
    head, _, body = quoted.partition("\n\n")
    tag = re.match(r"\s*\[Source\s+\d+\]", head)
    title = re.sub(r"^\s*\[Source\s+\d+\]\s*(?:ACT:\s*)?", "", head).split(" | ")[0].strip()
    short = f"{title} {tag.group(0).strip() if tag else ''}".strip()
    applies = next((x.strip() for x in head.split(" | ") if x.strip().lower().startswith("applies")), "")
    important = ["- This is the provision's own text from the retrieved source, not a summary.",
                 "- Verify the latest amended text on the official portal.",
                 "- This is legal information, not legal advice."]
    out = [f"## {h1}", short, ""]
    if style != "short":
        out += [f"## {h2}", (f"- {applies}" if applies else "").strip(), "", body.strip(), ""]
    out += [f"## {h3}", *important]
    return "\n".join(x for i, x in enumerate(out) if x or i == 0 or out[i - 1] != "")


def invoke_with_token_limit(chain, inputs: Dict[str, Any], provider: Optional[str] = None):
    """Invokes a prompt | llm | parser chain. If the provider rejects the requested output size (Groq
    on-demand tier: 'Request too large ... Limit N'), learns the limit and retries once with a model built
    for that limit (get_llm applies learned caps)."""
    from app.llm.provider import learn_token_limit
    try:
        return chain.invoke(inputs)
    except Exception as e:
        if not learn_token_limit(e):
            raise
        logger.info("Provider output-token limit learned; retrying with a smaller max_tokens.")
        llm = chain.middle[0] if chain.middle else None
        rebuilt = get_llm(provider=provider, model_name=getattr(llm, "model_name", None))
        return (chain.first | rebuilt | chain.last).invoke(inputs)


# ---- answer verification -------------------------------------------------------------------------

def strip_reasoning(text: str) -> str:
    """Reasoning models (qwen3, deepseek-r1) may emit <think>...</think> before the answer."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S | re.I)
    return re.sub(r"^\s*</?think>\s*", "", text).strip()


SOURCE_TAG_RE = re.compile(r"\[Source\s+(\d+)\]", re.I)


ACT_NAME_RE = re.compile(
    r"((?:The\s+)?(?:[A-Z][A-Za-z()&'\-]*,?\s+){1,7}?(?:Act|Code|Sanhita|Adhiniyam|Ordinance),?\s+(?:18|19|20)\d{2})")
CLAIM_WORDS_RE = re.compile(r"\b(?:years?|fine|imprison\w*|punish\w*|death|term|liable|penalt\w*|months?)\b", re.I)


def _plain(s: str) -> str:
    return re.sub(r"[\W_]+", " ", (s or "").lower()).strip()


def supported_text(documents: List[Document], extra_text: str = "") -> str:
    return _plain(" ".join(d.page_content + " " + str(d.metadata.get("act_name") or "") for d in documents)
                  + " " + extra_text)


def unsupported_act_names(answer: str, documents: List[Document], extra_text: str = "") -> List[str]:
    """Act names ("Hindu Undivided Family Act, 1939") that appear in the answer but in no source."""
    text = supported_text(documents, extra_text)
    out = []
    for m in ACT_NAME_RE.findall(answer or ""):
        name = re.sub(r"^The\s+", "", m.strip())
        if _plain(name) not in text and name not in out:
            out.append(name)
    return out


def drop_unsourced_claims(answer: str, documents: List[Document], extra_text: str = "") -> tuple:
    """Removes sentences that state what an old-law provision says when only its number came from the
    transition mappings (its text is not in the sources), and sentences naming an act that is in no source.
    Returns (answer, number_of_sentences_removed)."""
    from app.rag.strategies import CITE_RE
    source_nums = set()
    for d in documents:
        for f in ("section_no", "article_no", "rule_no", "regulation_no"):
            if d.metadata.get(f):
                source_nums.add(str(d.metadata[f]).upper())
        for x, y, z in CITE_RE.findall(d.page_content):
            source_nums.add((x or y or z).upper())
    map_only = {(x or y or z).upper() for x, y, z in CITE_RE.findall(extra_text or "")} - source_nums
    bad_acts = unsupported_act_names(answer, documents, extra_text)
    kept, removed = [], 0
    for line in (answer or "").split("\n"):
        out_parts = []
        for sent in re.split(r"(?<=[.!?])\s+", line):
            nums = {(x or y or z).upper() for x, y, z in CITE_RE.findall(sent)}
            claim_on_unsourced = bool(nums & map_only) and bool(CLAIM_WORDS_RE.search(sent))
            names_unsourced = any(a in sent for a in bad_acts)
            if claim_on_unsourced or names_unsourced:
                removed += 1
                continue
            out_parts.append(sent)
        kept.append(" ".join(out_parts))
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()
    return text, removed


def check_answer(answer: str, documents: List[Document], extra_text: str = "") -> Dict[str, Any]:
    """Provision numbers the answer cites that no source contains, act names no source contains, and
    [Source n] tags that do not exist."""
    from app.rag.strategies import verify_citations
    v = verify_citations(answer, documents, extra_text)
    tags = {int(n) for n in SOURCE_TAG_RE.findall(answer or "")}
    v["bad_source_tags"] = sorted(t for t in tags if not 1 <= t <= len(documents))
    v["source_tags_used"] = sorted(tags)
    v["unsupported_acts"] = unsupported_act_names(answer, documents, extra_text)
    v["ok"] = not v["unsupported"] and not v["bad_source_tags"] and not v["unsupported_acts"]
    return v


_DENIAL_RE = re.compile(r"(there is no|does not exist|no such|not (?:\w+ )?(?:included|present|found|available|contained|covered|in the (?:provided |retrieved )?sources)|does not appear|cannot find|can't find)", re.I)


def _denied_but_present(answer: str, query: str, documents: List[Document]) -> str:
    """The section number the user asked for, if the answer says it is missing while a source has it."""
    if not _DENIAL_RE.search(answer or ""):
        return ""
    asked = {n.upper() for n in re.findall(r"(?:section|sec|article|art|rule|धारा)\.?\s*(\d+[A-Za-z]{0,2})", query or "", re.I)}
    have = {str(d.metadata.get(f)).upper() for d in documents
            for f in ("section_no", "article_no", "rule_no", "regulation_no") if d.metadata.get(f)}
    hit = sorted(asked & have)
    return hit[0] if hit else ""


def _quote_provision(number: str, documents: List[Document]) -> str:
    """The matching source(s) quoted verbatim, with their authority header."""
    parts = []
    for i, d in enumerate(documents, 1):
        nums = {str(d.metadata.get(f)).upper() for f in ("section_no", "article_no", "rule_no", "regulation_no")
                if d.metadata.get(f)}
        if number.upper() in nums:
            body = re.sub(r"^\[Act:[^\]]+\]\s*-*\s*", "", d.page_content, flags=re.I).strip()
            head = source_header(i, d.metadata).strip("- ")
            parts.append(head + "\n\n" + body)
    return "\n\n".join(parts)


_BARE_LOOKUP_RE = re.compile(
    r"^\s*(?:(?:what is|what's|what does|show me|show|tell me about|give me|explain|read|text of)\s+)?"
    r"(?:the\s+)?(?:section|sec\.?|article|art\.?)\s+(\d+[A-Za-z]{0,2})(?:\s*\([\w]+\))*"
    r"(?:\s+(?:of|in)\s+(?:the\s+)?)?(?:\s+[\w,.()'&-]+){0,8}\s*\??\s*$", re.I)


def _verbatim_lookup(query: str, documents: List[Document]) -> str:
    """For a bare "section N of <Act>" question whose provision was retrieved: the provision quoted verbatim."""
    m = _BARE_LOOKUP_RE.match(query or "")
    if not m or not documents:
        return ""
    if re.search(r"\b(punish\w*|penalt\w*|difference|compare|why|how|when|can|should|apply|applies|meaning)\b", query, re.I):
        return ""
    return _quote_provision(m.group(1), documents[:3])


def verify_and_repair(answer: str, documents: List[Document], prompt, context_str: str, query: str,
                      provider: Optional[str], model_name: Optional[str], extra_text: str = ""):
    """If the answer cites provisions or sources that are not in the context, regenerate once with an
    explicit correction; if that still fails, keep the better answer and flag it. Returns (answer, report)."""
    report = check_answer(answer, documents, extra_text)
    # The model sometimes denies a provision that IS in the sources (e.g. a state's copy of a central Act).
    denied = _denied_but_present(answer, query, documents)
    if denied:
        report["ok"] = False
        report.setdefault("unsupported", [])
        report["denied_present"] = denied
    if report["ok"]:
        report["repaired"] = False
        answer, removed = drop_unsourced_claims(answer, documents, extra_text)
        report["claims_removed"] = removed
        if removed:
            answer += (chr(10) * 2 + "> Note: statements about provisions whose text is not in the retrieved sources "
                       "(for example the corresponding old-law section) were removed.")
        return answer, report
    problems = []
    if denied:
        problems.append(f"a claim that section/article {denied} does not exist, although it is in the sources "
                        f"(a state-amended copy of a central Act still contains it: answer from it and say which state's text it is)")
    if report["unsupported"]:
        problems.append("provision numbers not present in any source: " + ", ".join(report["unsupported"]))
    if report["unsupported_acts"]:
        problems.append("act names not present in any source: " + ", ".join(report["unsupported_acts"]))
    if report["bad_source_tags"]:
        problems.append("source tags that do not exist: " + ", ".join(f"[Source {t}]" for t in report["bad_source_tags"]))
    correction = (f"{query}\n\n(Correction required: your previous draft cited {'; '.join(problems)}. "
                  "Rewrite the answer using ONLY provisions and [Source n] tags that appear in the RETRIEVED LEGAL "
                  "SOURCES. If something is not in the sources, say it is not in the retrieved sources.)")
    try:
        llm = get_llm(provider=provider, model_name=model_name)
        retry = strip_reasoning(invoke_with_token_limit(prompt | llm | StrOutputParser(),
                                                        {"context": context_str, "query": correction}, provider))
        retry_report = check_answer(retry, documents, extra_text)
        fixed_denial = bool(denied) and not _denied_but_present(retry, query, documents)
        if fixed_denial or len(retry_report["unsupported"]) + len(retry_report["bad_source_tags"]) < \
                len(report["unsupported"]) + len(report["bad_source_tags"]):
            answer, report = retry, retry_report
    except Exception as e:
        logger.warning(f"Answer repair failed: {e}")
    report["repaired"] = True
    if denied and _denied_but_present(answer, query, documents):
        # The model still denies a provision that is in the sources: quote the source instead.
        answer = _quote_provision(denied, documents) or answer
    answer, removed = drop_unsourced_claims(answer, documents, extra_text)
    report["claims_removed"] = removed
    if removed:
        answer += (chr(10) * 2 + "> Note: statements that the retrieved sources do not support were removed from this answer.")
        report = {**check_answer(answer, documents, extra_text), "repaired": True, "claims_removed": removed}
    if not report["ok"]:
        refs = ", ".join(report["unsupported"] + [f"[Source {t}]" for t in report["bad_source_tags"]])
        answer += (f"\n\n> Note: this answer mentions {refs}, which could not be matched to the retrieved sources. "
                   "Treat those references with caution and verify them in the official text.")
    return answer, report



