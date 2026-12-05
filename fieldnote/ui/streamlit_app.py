#!/usr/bin/env python3
"""Fieldnote clerk UI (Chapter 47). A Streamlit client of the Chapter 43 door.

    streamlit run fieldnote/ui/streamlit_app.py

The app never files a job itself. It posts to POST /v1/extract and displays
the door's 200 / 422 / 503. Do not point it at a raw engine port.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Allow `streamlit run fieldnote/ui/streamlit_app.py` from the repo root or this file.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fieldnote.ui.door_client import DoorClient, DoorError
from fieldnote.ui.session import Session, Settings, Ticket

try:
    import streamlit as st
except ImportError as e:  # pragma: no cover
    raise SystemExit("streamlit is not installed. pip install streamlit, then retry.") from e


def get_session() -> Session:
    if "fn_session" not in st.session_state:
        st.session_state.fn_session = Session()
    return st.session_state.fn_session


def render():
    sess = get_session()
    st.set_page_config(page_title="Fieldnote", layout="centered")
    st.title("Fieldnote")
    st.caption("A clerk UI in front of the Chapter 43 door. 200 means filed. 422 means not filed.")

    with st.sidebar:
        st.header("Dest")
        url = st.text_input("Door URL", value=sess.settings.door_url)
        sess.settings.door_url = url.rstrip("/")
        sess.settings.clerk_name = st.text_input("Clerk name", value=sess.settings.clerk_name)
        sess.settings.show_dest = st.checkbox("Show target string", value=sess.settings.show_dest)
        client = DoorClient(sess.settings.door_url, timeout=30.0)
        try:
            h_status, h_body = client.health()
            r_status, r_body = client.ready()
        except DoorError as e:
            h_status, h_body, r_status, r_body = 0, {"error": str(e)}, 0, {}
        st.write(f"Health: **{h_status or 'down'}**")
        st.write(f"Ready: **{r_status or 'down'}**")
        if sess.settings.show_dest and isinstance(h_body, dict) and h_body.get("dest"):
            st.code(h_body["dest"])
        if st.button("Reset tickets"):
            sess.reset_tickets()
            st.rerun()
        if st.button("Reset all (including settings)"):
            sess.reset_all()
            st.rerun()
        st.caption("Do not point this URL at a raw llama-server or Ollama port. Filing lives in the door.")

    text = st.text_area("Job text", height=120, placeholder="Depot 14, lift 3, door stuck, waited 12 minutes…")
    if st.button("Submit to door", type="primary"):
        if not text.strip():
            st.warning("The door rejects an empty text with 400. Type a job first.")
        else:
            rid = sess.new_request_id()
            try:
                reply = client.extract(text.strip(), request_id=rid)
            except DoorError as e:
                st.error(str(e))
            else:
                rec = reply.body.get("record") if isinstance(reply.body, dict) else None
                err = None
                if isinstance(reply.body, dict):
                    err = reply.body.get("error")
                if reply.status == 503:
                    err = err or "door not accepting (cap or drain)"
                elif reply.status == 400:
                    err = err or "bad request"
                sess.add(Ticket(reply.request_id or rid, text.strip(), reply.status, reply.filed,
                                reply.dest, rec if isinstance(rec, dict) else None, err))
                st.rerun()

    if sess.last:
        t = sess.last
        if t.filed and t.status == 200:
            st.success(f"Filed ({t.request_id}).")
            if t.record:
                st.json(t.record)
        elif t.status == 422:
            st.warning(f"Answered, not filed ({t.request_id}).")
            if t.error:
                st.write(t.error)
        elif t.status == 503:
            st.error(f"503: the door refused the ticket ({t.request_id}). Retry later.")
        else:
            st.error(f"Status {t.status}: {t.error or 'see the door'}")

    st.subheader(f"Session tickets ({sess.filed_count} filed of {len(sess.tickets)})")
    for t in reversed(sess.tickets):
        flag = "filed" if t.filed else f"not filed ({t.status})"
        st.markdown(f"- `{t.request_id[:8]}` · **{flag}** · {t.text[:80]}")


if __name__ == "__main__":
    render()
