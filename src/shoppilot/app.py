"""Chat page for ShopPilot, with a role switch, memory and a staff approval queue for refunds.

Run:  setup/py.sh -m streamlit run src/shoppilot/app.py
This is a demo: the role and customer id are chosen in the sidebar. A real shop would take them from a login.
A customer never sees Approve / Refuse buttons: waiting refunds appear only on the staff view.
"""
import streamlit as st

from src.common.markdown import strip_links
from src.shoppilot.agent import ask, build_agent, default_judge, resume, returned_note, run_config
from src.shoppilot.llm import get_model

st.set_page_config(page_title="ShopPilot")
st.title("ShopPilot")

role = st.sidebar.radio("I am a", ["customer", "staff"])
customer_id = st.sidebar.number_input("Signed-in customer id", value=13085, step=1) if role == "customer" else None
approver = st.sidebar.text_input("Your name (needed to approve refunds)") if role == "staff" else ""
st.sidebar.caption("Demo only: a real system would use a login. To try a refund, ask as a customer, then switch to staff.")

chats = st.session_state.setdefault("chats", {})
key = (role, customer_id)
waiting_here = bool(chats.get(key, {}).get("pending"))
if st.sidebar.button("New conversation", disabled=waiting_here, help="A refund request is still waiting for staff." if waiting_here else None):
    chats.pop(key, None)
if key not in chats:
    try:
        llm = get_model()
        graph = build_agent(llm, role, judge=default_judge(llm))
    except RuntimeError as e:
        st.error(str(e))
        st.stop()
    chats[key] = {"graph": graph, "config": run_config(role, customer_id), "history": [], "pending": None}
chat = chats[key]


def record(target, result):
    target["pending"] = result["pending"]
    if result["pending"]:
        target["history"].append(("assistant", "Your refund request has been sent to a staff member."))
    else:
        used = ", ".join(result["tools_used"])
        target["history"].append(("assistant", result["answer"] + (f"\n\n*tools: {used}*" if used else "")))


if role == "staff":
    waiting = [(k, c) for k, c in chats.items() if c["pending"]]
    for i, (_, c) in enumerate(waiting):
        p = c["pending"]
        st.warning(f"Refund waiting: GBP {p['amount_gbp']:.2f} on order {p['invoice']} of customer {p['customer_id']} "
                   f"(order total GBP {p['order_total_gbp']:.2f}). Reason: {strip_links(str(p['reason']))}{returned_note(p)}")   # the reason is customer text
        yes, no = st.columns(2)
        approve = yes.button("Approve", key=f"yes{i}", disabled=not approver.strip())
        refuse = no.button("Refuse", key=f"no{i}", disabled=not approver.strip())
        if approve or refuse:
            try:
                result = resume(c["graph"], approve, approver.strip(), c["config"])
            except Exception as e:                       # nothing was decided: the request stays in the list
                st.error(f"Could not finish: {type(e).__name__}. The refund is still waiting.")
                st.stop()
            record(c, result)
            st.rerun()

for who, text in chat["history"]:
    st.chat_message(who).write(strip_links(text))

if chat["pending"]:
    st.info("Waiting for a staff member to decide on the refund.")
else:
    text = st.chat_input("Ask about orders, delivery, returns, products...")
    if text:
        chat["history"].append(("user", text))
        st.chat_message("user").write(strip_links(text))
        with st.spinner("Thinking..."):
            try:
                result = ask(chat["graph"], text, chat["config"])
            except Exception as e:
                st.error(f"Something went wrong: {type(e).__name__}")
                st.stop()
        record(chat, result)
        st.rerun()
