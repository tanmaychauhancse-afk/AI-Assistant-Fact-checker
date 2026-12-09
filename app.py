import sys
import re
import html
import threading
import streamlit as st
import time
import pyperclip
from pynput import mouse, keyboard
from src.pipeline import verify_comment_and_post, start_up

st.set_page_config(page_title="Local Social Media Fact-Checker", layout="wide")


def _extract_streaming_prose(raw_json_stream: str) -> str:
    """Extracts human-readable 'reasoning' or 'explanation' text as JSON tokens arrive."""
    matches = re.findall(r'"(?:explanation|reasoning)"\s*:\s*"((?:[^"\\]|\\.)*)', raw_json_stream)
    if not matches:
        return ""
    return matches[-1].replace('\\"', '"').replace("\\n", " ")


def _copy_highlighted_text() -> str:
    kb = keyboard.Controller()
    modifier = keyboard.Key.cmd if sys.platform == "darwin" else keyboard.Key.ctrl
    previous_clipboard = pyperclip.paste()

    pyperclip.copy("")
    with kb.pressed(modifier):
        kb.press("c")
        kb.release("c")
    time.sleep(0.08)

    selected = pyperclip.paste().strip()
    if not selected:
        pyperclip.copy(previous_clipboard)
    return selected


@st.cache_resource
def start_global_selection_service():
    start_up()
    shared_state = {
        "lock": threading.Lock(),
        "enabled": True,
        "status": "idle",
        "stage": "",
        "stream_buffer": "",
        "selected_text": "",
        "output": None,
        "history": [],
        "animated_id": None,
    }
    press_pos = [0, 0]
    tap_tracker = {"time": 0.0, "pos": (0, 0), "count": 0}

    def run_verification(text: str):
        raw_tokens = []

        def handle_stage(new_stage: str):
            raw_tokens.clear()
            with shared_state["lock"]:
                if shared_state["selected_text"] == text:
                    shared_state["stage"] = new_stage
                    shared_state["stream_buffer"] = ""

        def handle_token(token: str):
            raw_tokens.append(token)
            prose = _extract_streaming_prose("".join(raw_tokens))
            if prose:
                with shared_state["lock"]:
                    if shared_state["selected_text"] == text:
                        shared_state["stream_buffer"] = prose

        with shared_state["lock"]:
            if shared_state["selected_text"] == text:
                shared_state["stage"] = "Extracting claims & checking check-worthiness..."

        result = verify_comment_and_post(text, on_token=handle_token, on_stage=handle_stage)
        result["result_id"] = f"{time.time():.6f}"

        with shared_state["lock"]:
            if shared_state["selected_text"] == text:
                shared_state["status"] = "done"
                shared_state["stage"] = ""
                shared_state["stream_buffer"] = ""
                shared_state["output"] = result
            shared_state["history"].insert(0, result)
            shared_state["history"] = shared_state["history"][:16]

    def trigger_check(text: str):
        clean = text.strip()
        if len(clean) < 10:
            return

        with shared_state["lock"]:
            if clean == shared_state["selected_text"] and shared_state["status"] in {"verifying", "done"}:
                return
            shared_state["status"] = "verifying"
            shared_state["stage"] = "Analyzing claim check-worthiness..."
            shared_state["stream_buffer"] = ""
            shared_state["selected_text"] = clean
            shared_state["output"] = None

        threading.Thread(target=run_verification, args=(clean,), daemon=True).start()

    shared_state["trigger_check"] = trigger_check

    def capture_and_verify(expected_tap_count: int = 0):
        if expected_tap_count == 2:
            time.sleep(0.28)
            if tap_tracker["count"] >= 3:
                return
        else:
            time.sleep(0.06)
        selected = _copy_highlighted_text()
        trigger_check(selected)

    def on_click(x, y, button, pressed):
        if button != mouse.Button.left or not shared_state["enabled"]:
            return
        if pressed:
            press_pos[0], press_pos[1] = x, y
            return

        drag_distance = ((x - press_pos[0]) ** 2 + (y - press_pos[1]) ** 2) ** 0.5
        now = time.time()

        if drag_distance > 12:
            tap_tracker["count"] = 0
            threading.Thread(target=capture_and_verify, args=(0,), daemon=True).start()
            return
        tap_shift = ((x - tap_tracker["pos"][0]) ** 2 + (y - tap_tracker["pos"][1]) ** 2) ** 0.5
        if (now - tap_tracker["time"]) < 0.45 and tap_shift < 10:
            tap_tracker["count"] += 1
        else:
            tap_tracker["count"] = 1

        tap_tracker["time"] = now
        tap_tracker["pos"] = (x, y)

        if tap_tracker["count"] >= 2:
            threading.Thread(target=capture_and_verify, args=(tap_tracker["count"],), daemon=True).start()

    listener = mouse.Listener(on_click=on_click)
    listener.daemon = True
    listener.start()
    return shared_state


def render_wrapped_selection(text: str, verdict_tag: str):
    palette = {
        "LOADING": ("#eff6ff", "#3b82f6"),
        "SUPPORTS": ("#ecfdf5", "#059669"),
        "REFUTES": ("#fef2f2", "#dc2626"),
        "MIXED": ("#fffbeb", "#d97706"),
        "NOT_ENOUGH_INFO": ("#fffbeb", "#d97706"),
        "NOT_CHECKWORTHY": ("#f3f4f6", "#6b7280"),
    }
    bg_color, border_color = palette.get(verdict_tag, ("#f3f4f6", "#6b7280"))
    safe_text = html.escape(text)

    st.markdown(
        f"""
        <div style="
            background-color: {bg_color};
            border-left: 4px solid {border_color};
            padding: 12px 16px;
            border-radius: 6px;
            white-space: pre-wrap;
            overflow-wrap: break-word;
            word-break: break-word;
            font-size: 15px;
            line-height: 1.55;
            color: #111827;
            margin-bottom: 12px;
        ">{safe_text}</div>
        """,
        unsafe_allow_html=True,
    )


def _overall_tags(output: dict) -> str:
    if not output or not output.get("is_checkworthy") or not output.get("result"):
        return "NOT_CHECKWORTHY"
    verdicts = {r.get("verdict", "NOT_ENOUGH_INFO") for r in output["result"]}

    if "REFUTES" in verdicts:
        return "REFUTES"
    if verdicts == {"SUPPORTS"}:
        return "SUPPORTS"
    if "SUPPORTS" in verdicts:
        return "MIXED"
    return "NOT_ENOUGH_INFO"


def _word_stream(text: str, delay: float = 0.025):
    """Yields words progressively for st.write_stream on newly completed verdicts."""
    for word in text.split(" "):
        yield word + " "
        time.sleep(delay)


state = start_global_selection_service()
head_col, toggle_col = st.columns([4, 1.5])

with head_col:
    st.title("Local Fact-Checking Assistant")
    st.caption("Highlight text on-screen or paste below for verification.")
with toggle_col:
    st.write("")
    watcher_on = st.toggle("Global Text Watcher", value=state["enabled"])
    state["enabled"] = watcher_on

with st.form("manual_verify", clear_on_submit=False):
    manual_text = st.text_area("Paste claim or social media post", height=90, placeholder="Enter text to verify...")
    btn_col1, btn_col2 = st.columns([1, 6])
    with btn_col1:
        submitted = st.form_submit_button("Verify Text", type="primary")
    with btn_col2:
        cleared = st.form_submit_button("Clear")

    if submitted and manual_text.strip():
        with state["lock"]:
            state["selected_text"] = ""
        state["trigger_check"](manual_text)
    elif cleared:
        with state["lock"]:
            state["status"] = "idle"
            state["selected_text"] = ""
            state["stream_buffer"] = ""
            state["output"] = None


@st.fragment(run_every="0.2s")
def live_watcher():
    with state["lock"]:
        status = state["status"]
        stage = state["stage"]
        stream_buffer = state["stream_buffer"]
        selected_text = state["selected_text"]
        output = state["output"]
        history = list(state["history"])
        animated_id = state["animated_id"]

    if status == "idle":
        if state["enabled"]:
            st.info("Listening for left-click text selections across your screen...")
        else:
            st.warning("Global Text Watcher is off; enter text manually.")
    elif status == "verifying":
        st.subheader("Verifying Highlighted Selection...")
        if stage:
            st.caption(stage)
        render_wrapped_selection(selected_text, "LOADING")
        if stream_buffer:
            st.markdown(f"**Live Reasoning:** {html.escape(stream_buffer)} ▌")
    elif status == "done" and output:
        tag = _overall_tags(output)
        result_id = output.get("result_id")
        should_animate = result_id is not None and result_id != animated_id

        st.subheader(f"Latest Selection Result - {tag} ({output.get('total_latency_seconds', 0)}s)")
        render_wrapped_selection(selected_text, tag)

        if not output.get("is_checkworthy") or not output.get("result"):
            reasoning = output.get("reasoning", "No verifiable claims found.")
            if should_animate:
                st.write_stream(_word_stream(reasoning))
            else:
                st.caption(reasoning)
        else:
            for idx, item in enumerate(output["result"], 1):
                with st.container(border=True):
                    st.markdown(f"**Claim #{idx}:** {item['claim']}")
                    st.markdown(f"**Verdict:** `{item['verdict']}` | **Confidence:** `{item['confidence']:.2f}`")
                    if should_animate:
                        st.write_stream(_word_stream(item["explanation"]))
                    else:
                        st.write(item["explanation"])
                    if item.get("discrepancies") and item["discrepancies"] != "None":
                        st.caption(f"Discrepancies: {item['discrepancies']}")
                    for src in item.get("sources", []):
                        st.markdown(f"- [{src['domain']}]({src['url']}): {src['snippet']}")

        if should_animate:
            with state["lock"]:
                state["animated_id"] = result_id

    if len(history) > 1:
        with st.expander(f"Recent Checks ({len(history) - 1} earlier)"):
            for past in history[1:]:
                st.markdown(f"- **{_overall_tags(past)}**: {past['input_text'][:120]}...")


live_watcher()