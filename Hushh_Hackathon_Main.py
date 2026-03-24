import os
import json
import streamlit as st
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="hushh.ai — Welcome", page_icon="🤫", layout="wide")

#  CUSTOM CSS

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&display=swap');
* { font-family: 'Space Grotesk', sans-serif !important; }

.chat-row { display:flex; align-items:flex-end; gap:10px; margin:10px 0; }
.chat-row.user-row { flex-direction:row-reverse; }
.chat-row.kai-row  { flex-direction:row; }

.avatar {
    width:38px; height:38px; border-radius:50%;
    display:flex; align-items:center; justify-content:center;
    font-size:18px; flex-shrink:0;
}
.avatar-kai  { background:linear-gradient(135deg,#7b2ff7,#f107a3); }
.avatar-user { background:linear-gradient(135deg,#0ea5e9,#6366f1); }

.bubble {
    max-width:65%; padding:12px 16px; border-radius:18px;
    font-size:14px; line-height:1.55;
}
.bubble-kai {
    background:rgba(123,47,247,0.12); border:1px solid rgba(123,47,247,0.25);
    border-bottom-left-radius:4px; color:#e2e8f0;
}
.bubble-user {
    background:rgba(14,165,233,0.12); border:1px solid rgba(14,165,233,0.25);
    border-bottom-right-radius:4px; color:#e2e8f0; text-align:right;
}
.chat-name { font-size:11px; font-weight:600; letter-spacing:0.05em; margin-bottom:4px; opacity:0.6; }
.chat-name-kai  { color:#a78bfa; }
.chat-name-user { color:#38bdf8; text-align:right; }

.xp-bar-container {
    background:#1a1a2e; border-radius:20px; padding:3px;
    margin:8px 0 4px 0; border:1px solid #2d2d4e; overflow:hidden;
}
.xp-bar-fill {
    height:22px; border-radius:17px;
    background:linear-gradient(90deg,#7b2ff7,#f107a3,#ff6b35);
    background-size:200% 100%; animation:shimmer 2s infinite linear;
    display:flex; align-items:center; justify-content:flex-end;
    padding-right:10px; transition:width 1s cubic-bezier(.4,2,.6,1); min-width:40px;
}
.xp-bar-text { font-size:11px; font-weight:700; color:white; }
@keyframes shimmer { 0%{background-position:200% 0} 100%{background-position:-200% 0} }

.reward-badge {
    display:inline-block; padding:4px 12px; border-radius:20px;
    font-size:12px; font-weight:600; margin:3px;
    animation:popIn 0.4s cubic-bezier(.4,2,.6,1);
}
@keyframes popIn { 0%{transform:scale(0.5);opacity:0} 100%{transform:scale(1);opacity:1} }

.agent-card {
    border-radius:12px; padding:14px 18px; margin:7px 0; border-left:4px solid;
    animation:slideIn 0.5s ease;
}
@keyframes slideIn { from{opacity:0;transform:translateX(-16px)} to{opacity:1;transform:none} }
.agent-finance  { background:rgba(16,185,129,0.1);  border-color:#10b981; }
.agent-wellness { background:rgba(99,102,241,0.1);   border-color:#6366f1; }
.agent-focus    { background:rgba(245,158,11,0.1);   border-color:#f59e0b; }
.agent-travel   { background:rgba(239,68,68,0.1);    border-color:#ef4444; }
.agent-learning { background:rgba(14,165,233,0.1);   border-color:#0ea5e9; }
.agent-social   { background:rgba(217,70,239,0.1);   border-color:#d946ef; }

.vault-row {
    display:flex; align-items:center; gap:12px; padding:10px 14px;
    border-radius:10px; background:rgba(255,255,255,0.03);
    margin:5px 0; border:1px solid rgba(255,255,255,0.06);
}
.vault-key   { color:#a78bfa; font-weight:600; font-size:13px; min-width:160px; }
.vault-value { color:#e2e8f0; font-size:13px; flex:1; }

.level-pill {
    display:inline-block; padding:2px 14px; border-radius:20px;
    font-size:13px; font-weight:700; letter-spacing:0.04em;
}
</style>
""", unsafe_allow_html=True)


#  LLM SETUP

llm = ChatGroq(
    groq_api_key=os.getenv("GROQ_API_KEY"),
    model_name="llama-3.1-8b-instant",
    temperature=0.7
)
extractor_llm = ChatGroq(
    groq_api_key=os.getenv("GROQ_API_KEY"),
    model_name="llama-3.1-8b-instant",
    temperature=0
)


#  PREFERENCE SCHEMA
#  Kai asks ONE field per turn, in order.
#  Each entry has: key, icon, label, question.
PREF_SCHEMA = [
    {"key": "occupation",     "icon": "💼", "label": "Occupation",
     "question": "What do you do day-to-day — studying, working, freelancing, or something else?"},
    {"key": "interests",      "icon": "❤️", "label": "Interests",
     "question": "What are you genuinely passionate about outside of work or studies?"},
    {"key": "lifestyle",      "icon": "🏃", "label": "Lifestyle",
     "question": "How would you describe your lifestyle — active and on-the-go, or more relaxed and steady?"},
    {"key": "time_preference","icon": "⏰", "label": "Time Preference",
     "question": "Are you more of a morning person or a night owl?"},
    {"key": "top_pain_point", "icon": "😤", "label": "Top Pain Point",
     "question": "What's the one thing you really wish you could fix or improve right now?"},
    {"key": "spending_habits","icon": "💳", "label": "Spending Habits",
     "question": "When it comes to money, are you a natural saver or do you tend to spend freely?"},
    {"key": "social_style",   "icon": "🤝", "label": "Social Style",
     "question": "Would you say you're more of an introvert, extrovert, or somewhere in between?"},
    {"key": "learning_style", "icon": "📚", "label": "Learning Style",
     "question": "When you want to learn something new, do you prefer reading, watching videos, or hands-on practice?"},
    {"key": "motivation_type","icon": "⚡", "label": "Motivation Type",
     "question": "What drives you most — personal achievement, recognition, social impact, or inner satisfaction?"},
    {"key": "stress_triggers","icon": "😰", "label": "Stress Triggers",
     "question": "What kinds of situations tend to stress you out the most?"},
    {"key": "data_comfort",   "icon": "🔒", "label": "Data Comfort",
     "question": "How comfortable are you with apps using your data to personalise your experience — fully private, selective, or fully open?"},
    {"key": "dream_outcome",  "icon": "✨", "label": "Dream Outcome",
     "question": "If everything went perfectly over the next year, what would your life look like?"},
]

PREF_FIELDS = ["goal"] + [p["key"] for p in PREF_SCHEMA]
FIELD_ICONS  = {"goal": "🎯", **{p["key"]: p["icon"] for p in PREF_SCHEMA}}


#  GAMIFICATION
LEVELS = [
    (0,  "🌱 Seedling",     "#6b7280"),
    (15, "⚡ Spark",        "#f59e0b"),
    (30, "🔥 Explorer",     "#f97316"),
    (50, "🚀 Navigator",    "#6366f1"),
    (70, "💎 Insider",      "#8b5cf6"),
    (90, "🏆 Hushh Master", "#f107a3"),
]
MILESTONE_REWARDS = {
    1:  ("🎯", "First Insight",  "#10b981"),
    3:  ("⚡", "Getting Warmer", "#f59e0b"),
    5:  ("🔥", "On a Roll",      "#f97316"),
    7:  ("🚀", "Deep Dive",      "#6366f1"),
    10: ("💎", "Power User",     "#8b5cf6"),
    13: ("🏆", "Fully Known",    "#f107a3"),
}

def get_level(pct):
    for threshold, label, color in reversed(LEVELS):
        if pct >= threshold:
            return label, color
    return LEVELS[0][1], LEVELS[0][2]

def count_filled(prefs):
    return sum(1 for f in PREF_FIELDS if f in prefs and prefs[f])


#  SESSION STATE

defaults = {
    "page":          "signup",
    "user":          {},
    "messages":      [],
    "preferences":   {},
    "signup_goal":   "",
    "earned_badges": [],
    "prev_filled":   0,
    "field_index":   0,   
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


#  TARGETED SINGLE-FIELD EXTRACTOR

def extract_single_field(field_key: str, field_label: str, user_message: str):
    prompt = f"""You are a preference extraction engine.
The user was just asked about their "{field_label}".
Their reply: "{user_message}"

Extract ONLY the value for "{field_key}" from this reply.
Rules:
- If field is "interests": return a JSON array e.g. ["reading","cycling"]
- For all other fields: return a plain string (no quotes, no JSON, no explanation)
- If the user clearly did not answer, return exactly: UNKNOWN
- Keep values short and factual (under 10 words)
- Do NOT infer things not mentioned in the reply

Return ONLY the value or UNKNOWN."""

    resp = extractor_llm.invoke([HumanMessage(content=prompt)])
    raw  = resp.content.strip().strip('"').strip("'")

    if raw.upper() == "UNKNOWN" or not raw:
        return None
    if field_key == "interests":
        try:
            val = json.loads(raw)
            return val if isinstance(val, list) else [raw]
        except Exception:
            return [r.strip() for r in raw.split(",") if r.strip()]
    return raw


#  XP BAR

def render_xp_bar():
    filled = count_filled(st.session_state.preferences)
    total  = len(PREF_FIELDS)
    pct    = int(filled / total * 100)

    if filled in MILESTONE_REWARDS and filled not in st.session_state.earned_badges:
        st.session_state.earned_badges.append(filled)
        icon, name, _ = MILESTONE_REWARDS[filled]
        st.toast(f"{icon} Badge unlocked: **{name}**!", icon="🎉")

    level_label, level_color = get_level(pct)
    col1, col2 = st.columns([5, 1])
    with col1:
        st.markdown(
            f'<div style="display:flex;justify-content:space-between;margin-bottom:4px;">'
            f'<span style="font-size:13px;color:#a78bfa;font-weight:600;">Kai\'s knowledge of you</span>'
            f'<span style="font-size:13px;color:#e2e8f0;">{filled} / {total} insights · {pct}%</span>'
            f'</div>'
            f'<div class="xp-bar-container">'
            f'<div class="xp-bar-fill" style="width:{max(pct,3)}%;">'
            f'<span class="xp-bar-text">{pct}% XP</span>'
            f'</div></div>',
            unsafe_allow_html=True
        )
    with col2:
        st.markdown(
            f'<div class="level-pill" style="background:{level_color}22;color:{level_color};'
            f'border:1px solid {level_color}44;margin-top:20px;">{level_label}</div>',
            unsafe_allow_html=True
        )
    if st.session_state.earned_badges:
        st.markdown("".join(
            f'<span class="reward-badge" style="background:{MILESTONE_REWARDS[b][2]}22;'
            f'color:{MILESTONE_REWARDS[b][2]};border:1px solid {MILESTONE_REWARDS[b][2]}44;">'
            f'{MILESTONE_REWARDS[b][0]} {MILESTONE_REWARDS[b][1]}</span>'
            for b in st.session_state.earned_badges
        ), unsafe_allow_html=True)
    st.session_state.prev_filled = filled
    return pct


#  CHAT BUBBLE RENDERER
#  Kai → left, purple.   User → right, blue.

def render_chat_bubbles(messages):
    for msg in messages:
        if msg["role"] == "assistant":
            st.markdown(
                f'<div class="chat-row kai-row">'
                f'<div class="avatar avatar-kai">🤫</div>'
                f'<div><div class="chat-name chat-name-kai">KAI</div>'
                f'<div class="bubble bubble-kai">{msg["content"]}</div>'
                f'</div></div>',
                unsafe_allow_html=True
            )
        else:
            name    = st.session_state.user.get("name", "You")
            initial = name[0].upper()
            st.markdown(
                f'<div class="chat-row user-row">'
                f'<div class="avatar avatar-user">{initial}</div>'
                f'<div><div class="chat-name chat-name-user">{name.upper()}</div>'
                f'<div class="bubble bubble-user">{msg["content"]}</div>'
                f'</div></div>',
                unsafe_allow_html=True
            )


#  AGENTS

AGENTS = [
    {"icon":"💸","title":"Finance Agent","css":"agent-finance",
     "desc":"Track expenses, split bills, monitor subscriptions & savings goals.",
     "keywords":{"interests":["finance","money","budget","saving","invest","petrol","fuel"],
                 "goal":["finance","money","budget","save","invest","expense","petrol"],
                 "top_pain_point":["expense","money","budget","petrol","bills"],
                 "spending_habits":["spender","impulsive"]}},
    {"icon":"🧘","title":"Wellness Coach","css":"agent-wellness",
     "desc":"Habit tracking, sleep analysis, stress alerts & personalised routines.",
     "keywords":{"interests":["fitness","health","wellness","sleep","gym","calisthenics","yoga"],
                 "goal":["health","fit","wellness","sleep","habit"],
                 "stress_triggers":["*"],"lifestyle":["active","busy"]}},
    {"icon":"🎯","title":"Focus Assistant","css":"agent-focus",
     "desc":"Weekly planning, time blocking & smart reminders.",
     "keywords":{"interests":["productivity","focus","planning","study"],
                 "goal":["productive","focus","plan","study","career"],
                 "occupation":["student","developer","engineer","manager","freelancer"],
                 "motivation_type":["achievement","intrinsic"]}},
    {"icon":"🗺️","title":"Travel & Experience Planner","css":"agent-travel",
     "desc":"Trip discovery, budget travel hacks & local experiences.",
     "keywords":{"interests":["travel","trips","exploring","adventure","places","bike"],
                 "goal":["travel","explore","trip","adventure"]}},
    {"icon":"📚","title":"Learning Navigator","css":"agent-learning",
     "desc":"Curated courses & skill paths matched to how you learn.",
     "keywords":{"interests":["learning","reading","courses","books","coding","tech"],
                 "goal":["learn","skill","course","study","grow"],
                 "learning_style":["*"]}},
    {"icon":"🤝","title":"Connection Hub","css":"agent-social",
     "desc":"Find like-minded people & social accountability partners.",
     "keywords":{"interests":["social","community","friends","networking"],
                 "social_style":["extrovert","ambivert"],
                 "motivation_type":["social"]}},
]

def should_show_agent(agent, prefs):
    for pref_key, keywords in agent["keywords"].items():
        val = str(prefs.get(pref_key, "")).lower()
        for kw in keywords:
            if kw == "*" and val:   return True
            if kw in val:           return True
    return False


#  DASHBOARD

def render_dashboard():
    prefs = st.session_state.preferences
    name  = st.session_state.user.get("name", "there")

    st.markdown(f"## Welcome, {name}! Your space is live.")
    render_xp_bar()

    idx = st.session_state.field_index
    if idx < len(PREF_SCHEMA):
        st.caption(f"💡 Kai's next question will unlock: **{PREF_SCHEMA[idx]['label']}**")

    st.divider()
    st.markdown("#### 🤖 Your Personalised Agents")
    active = [a for a in AGENTS if should_show_agent(a, prefs)]

    if not active:
        st.markdown(
            '<div style="color:#6b7280;font-size:14px;padding:12px;">'
            '🔒 Chat with Kai below to unlock your personalised agents.</div>',
            unsafe_allow_html=True
        )
    else:
        for a in active:
            st.markdown(
                f'<div class="agent-card {a["css"]}">'
                f'<strong>{a["icon"]} {a["title"]}</strong><br>'
                f'<span style="font-size:13px;color:#cbd5e1;">{a["desc"]}</span>'
                f'</div>', unsafe_allow_html=True
            )
        locked = len(AGENTS) - len(active)
        if locked:
            st.caption(f"🔒 {locked} more agent(s) hidden — keep chatting to unlock.")

    pain  = prefs.get("top_pain_point", "")
    dream = prefs.get("dream_outcome", "")
    if pain:
        st.divider()
        st.markdown(
            f'<div class="agent-card" style="background:rgba(248,113,113,0.08);'
            f'border-left:4px solid #f87171;border-radius:12px;">'
            f'<strong>🎯 Kai noticed your main challenge:</strong><br>'
            f'<span style="color:#fca5a5;font-size:14px;">{pain}</span><br><br>'
            f'<span style="font-size:13px;color:#cbd5e1;">'
            f'① Track and reduce <em>{pain}</em> automatically<br>'
            f'② Set a smart alert for this category<br>'
            f'③ Find community tips from people solving the same problem</span>'
            f'</div>', unsafe_allow_html=True
        )
    if dream:
        st.markdown(
            f'<div class="agent-card" style="background:rgba(167,139,250,0.08);'
            f'border-left:4px solid #a78bfa;border-radius:12px;margin-top:8px;">'
            f'<strong>✨ Your dream outcome:</strong><br>'
            f'<span style="color:#c4b5fd;font-size:14px;font-style:italic;">"{dream}"</span>'
            f'</div>', unsafe_allow_html=True
        )


#  PAGE 1 — SIGNUP

if st.session_state.page == "signup":
    st.markdown("# 🤫 hushh.ai")
    st.markdown("### Your data, your business.")
    st.divider()

    name    = st.text_input("Your name")
    email   = st.text_input("Email address")
    goal    = st.text_input(
        "What brings you to hushh? (tell us in your own words)",
        placeholder="e.g. I want to stop wasting money on petrol and plan better trips"
    )
    consent = st.checkbox(
        "I consent to hushh collecting my preferences to personalise "
        "my experience. I can view and delete this data anytime from my Preference Vault."
    )

    if st.button("Continue with Kai →"):
        if name and email and goal and consent:
            st.session_state.user        = {"name": name, "email": email}
            st.session_state.signup_goal = goal
            st.session_state.preferences = {"goal": goal}  
            st.session_state.messages    = []
            st.session_state.field_index = 0
            st.session_state.page        = "dashboard"
            st.rerun()
        else:
            st.warning("Please fill in all fields and check the consent box.")


#  PAGE 2 — DASHBOARD + VAULT

elif st.session_state.page == "dashboard":

    tab_dash, tab_vault = st.tabs(["My Dashboard", "My Preference Vault"])

    with tab_dash:
        render_dashboard()
        st.divider()
        st.markdown("#### 💬 Chat with Kai")
        st.caption("Every answer unlocks exactly one new insight and earns XP.")

        # ── BUILD KAI SYSTEM PROMPT ──────────────────────────────
        
        idx = st.session_state.field_index
        if idx < len(PREF_SCHEMA):
            current_q     = PREF_SCHEMA[idx]["question"]
            current_label = PREF_SCHEMA[idx]["label"]
        else:
            current_q     = "Is there anything else you'd like to share with me?"
            current_label = "open chat"

        KAI_SYSTEM = f"""You are Kai — hushh.ai's warm, friendly Personal Data Agent.
User's name: {st.session_state.user.get('name','there')}
User's stated goal: {st.session_state.signup_goal}
What Kai already knows: {json.dumps(st.session_state.preferences, indent=2)}

YOUR JOB THIS TURN:
- Acknowledge the user's previous answer in one warm sentence (skip this on the first message).
- Then ask EXACTLY this question, worded naturally:
  "{current_q}"
- Keep your total reply to 2 sentences maximum.
- Ask about NOTHING else this turn. Do not list what you know."""

        post_msgs = [m for m in st.session_state.messages if m.get("phase") == "dashboard"]

        # Auto-greet on first load
        if not post_msgs:
            with st.spinner("Kai is getting ready..."):
                greeting = llm.invoke([
                    SystemMessage(content=KAI_SYSTEM),
                    HumanMessage(content=(
                        f"[System: First load. Greet {st.session_state.user.get('name','the user')} "
                        f"warmly, tell them their dashboard starts at 0% and grows as they chat, "
                        f"then ask the first question. Max 3 sentences.]"
                    ))
                ])
            first_msg = {"role": "assistant", "content": greeting.content, "phase": "dashboard"}
            st.session_state.messages.append(first_msg)
            post_msgs = [first_msg]
            st.rerun()

        render_chat_bubbles(post_msgs)

        if user_msg := st.chat_input("Reply to Kai..."):
            # Save user message
            st.session_state.messages.append({"role": "user", "content": user_msg, "phase": "dashboard"})

            # ── EXTRACT exactly ONE field ────────────────────────
            
            if idx < len(PREF_SCHEMA):
                field_key   = PREF_SCHEMA[idx]["key"]
                field_label = PREF_SCHEMA[idx]["label"]
                extracted   = extract_single_field(field_key, field_label, user_msg)
                if extracted:
                    st.session_state.preferences[field_key] = extracted
                st.session_state.field_index += 1 

            # Build updated prompt for Kai's reply (now pointing at next field)
            new_idx = st.session_state.field_index
            if new_idx < len(PREF_SCHEMA):
                next_q = PREF_SCHEMA[new_idx]["question"]
            else:
                next_q = "Is there anything else you'd like to share with me?"

            KAI_REPLY = f"""You are Kai — hushh.ai's warm Personal Data Agent.
User's name: {st.session_state.user.get('name','there')}
What Kai knows: {json.dumps(st.session_state.preferences, indent=2)}

YOUR JOB:
- Acknowledge what the user just said (1 warm sentence).
- Then ask this next question naturally: "{next_q}"
- Total reply: 2 sentences max. Ask nothing else."""

            history = [SystemMessage(content=KAI_REPLY)]
            for m in [x for x in st.session_state.messages if x.get("phase") == "dashboard"][-8:]:
                cls = HumanMessage if m["role"] == "user" else AIMessage
                history.append(cls(content=m["content"]))

            resp = llm.invoke(history)
            st.session_state.messages.append(
                {"role": "assistant", "content": resp.content, "phase": "dashboard"}
            )
            st.rerun()

    
    with tab_vault:
        st.markdown("## 🔐 Your Preference Vault")
        st.caption("Everything Kai knows about you. You own it. Delete anything, anytime.")
        render_xp_bar()
        st.divider()

        prefs = st.session_state.preferences
        if prefs:
            for field_key in PREF_FIELDS:
                if field_key in prefs and prefs[field_key]:
                    icon        = FIELD_ICONS.get(field_key, "•")
                    val         = prefs[field_key]
                    display_val = ", ".join(val) if isinstance(val, list) else str(val)
                    col1, col2  = st.columns([5, 1])
                    with col1:
                        st.markdown(
                            f'<div class="vault-row">'
                            f'<span class="vault-key">{icon} {field_key.replace("_"," ").title()}</span>'
                            f'<span class="vault-value">{display_val}</span>'
                            f'</div>', unsafe_allow_html=True
                        )
                    with col2:
                        if st.button("🗑", key=f"del_{field_key}"):
                            del st.session_state.preferences[field_key]
                            st.rerun()

            missing = [f for f in PREF_FIELDS if f not in prefs or not prefs[f]]
            if missing:
                st.markdown("##### 🔒 Not yet discovered")
                st.markdown("".join(
                    f'<span style="display:inline-block;padding:3px 10px;margin:3px;'
                    f'border-radius:8px;background:rgba(255,255,255,0.05);'
                    f'color:#4b5563;font-size:12px;border:1px solid rgba(255,255,255,0.08);">'
                    f'{FIELD_ICONS.get(f,"•")} {f.replace("_"," ").title()}</span>'
                    for f in missing
                ), unsafe_allow_html=True)
                st.caption("Go to the Dashboard tab and keep chatting with Kai to unlock these.")
        else:
            st.info("No preferences stored yet. Chat with Kai on the Dashboard tab.")

        st.divider()
        col_a, col_b = st.columns([2, 1])
        col_a.caption("Deleting all data resets your personalisation.")
        if col_b.button("🗑 Delete ALL my preference data", type="secondary"):
            st.session_state.preferences   = {}
            st.session_state.earned_badges = []
            st.session_state.prev_filled   = 0
            st.session_state.field_index   = 0
            st.session_state.messages      = []
            st.success("All preference data deleted. Refresh to restart with Kai.")
            st.rerun()
