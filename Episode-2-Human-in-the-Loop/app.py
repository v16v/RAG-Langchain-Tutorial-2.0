import streamlit as st
from typing import TypedDict, Optional, Dict, Any
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt, Command
from langgraph.checkpoint.memory import MemorySaver
from dotenv import load_dotenv
import os

load_dotenv()
openai_api_key  = os.getenv("OPENAI_API_KEY")

# -----------------------------------------------------------------------------
# 1. Page Configuration & Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="VDLCI Credit | HITL Risk Engine",
    page_icon="",
    layout="wide"
)

st.title("VDLCI Capital: Merchant Working Capital Desk")
st.caption("Season 2, Episode 2: Human-in-the-Loop (HITL) Lending Engine powered by LangGraph Interrupts")

# -----------------------------------------------------------------------------
# 2. State & Graph Definition
# -----------------------------------------------------------------------------
class MerchantLoanState(TypedDict):
    merchant_name: str
    city: str
    monthly_sales: float
    cibil_score: int
    requested_amount: float
    risk_tier: str
    ai_recommendation: str
    human_decision: Optional[Dict[str, Any]]
    final_disbursement_status: str

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.0,api_key=openai_api_key)

def audit_application_node(state: MerchantLoanState) -> Dict[str, Any]:
    prompt = f"""You are a veteran Indian commercial underwriting officer.
Merchant: {state['merchant_name']} based in {state['city']}
Declared Monthly Sales: ₹{state['monthly_sales']:,.2f}
CIBIL Score: {state['cibil_score']}
Loan Amount Requested: ₹{state['requested_amount']:,.2f}

Evaluate if the loan is viable. 
Assign a Risk Tier (LOW, MEDIUM, HIGH) and explain why in 2 concise sentences."""

    response = llm.invoke([SystemMessage(content=prompt)])
    
    # Simple risk grading rule
    if state["cibil_score"] >= 750 and state["requested_amount"] <= (state["monthly_sales"] * 1.5):
        risk = "LOW"
    elif state["cibil_score"] >= 680:
        risk = "MEDIUM"
    else:
        risk = "HIGH"
        
    return {
        "risk_tier": risk,
        "ai_recommendation": response.content
    }

def compliance_gate_node(state: MerchantLoanState) -> Dict[str, Any]:
    # RBI / NBFC Compliance Rule:
    # Loans exceeding ₹2,00,000 (2 Lakhs) OR HIGH risk tier MUST be paused for Human Credit Manager Sign-Off
    requires_human_approval = state["requested_amount"] > 200000 or state["risk_tier"] == "HIGH"
    
    if requires_human_approval:
        # INTERRUPT! Graph execution freezes here and saves state to checkpointer
        review_packet = {
            "title": "CREDIT COMMITTEE ACTION REQUIRED",
            "merchant": state["merchant_name"],
            "amount": state["requested_amount"],
            "risk_tier": state["risk_tier"],
            "ai_summary": state["ai_recommendation"],
            "guideline": "Mandatory 4-eye sign-off required for exposure > ₹2,00,000 or High Risk classification."
        }
        
        # When execution resumes via Command(resume=...), the returned dict assigns directly here
        manager_decision = interrupt(review_packet)
        return {"human_decision": manager_decision}
    
    # If safe and low ticket, bypass human intervention
    return {
        "human_decision": {
            "approved": True,
            "officer_name": "AUTO_APPROVAL_SYSTEM",
            "notes": "Fast-track approved within algorithmic risk threshold."
        }
    }

def disbursement_node(state: MerchantLoanState) -> Dict[str, Any]:
    decision = state.get("human_decision", {})
    if decision.get("approved", False):
        status = f"DISBURSED: ₹{state['requested_amount']:,.2f} credited to {state['merchant_name']}'s current account. Signed by {decision.get('officer_name')}."
    else:
        status = f"REJECTED: Application denied. Reason: {decision.get('notes', 'Failed underwriting policy criteria')}."
        
    return {"final_disbursement_status": status}

# -----------------------------------------------------------------------------
# 3. Graph Assembly & Compilation
# -----------------------------------------------------------------------------
@st.cache_resource
def build_lending_graph():
    workflow = StateGraph(MerchantLoanState)
    
    workflow.add_node("audit_application", audit_application_node)
    workflow.add_node("compliance_gate", compliance_gate_node)
    workflow.add_node("disbursement", disbursement_node)
    
    workflow.add_edge(START, "audit_application")
    workflow.add_edge("audit_application", "compliance_gate")
    workflow.add_edge("compliance_gate", "disbursement")
    workflow.add_edge("disbursement", END)
    
    # Durable checkpointer is mandatory for interrupt support
    memory = MemorySaver()
    return workflow.compile(checkpointer=memory)

credit_engine = build_lending_graph()

# -----------------------------------------------------------------------------
# 4. Streamlit Session State Initialization
# -----------------------------------------------------------------------------
if "thread_id" not in st.session_state:
    st.session_state.thread_id = "CHAI-TXN-8801"
if "pipeline_running" not in st.session_state:
    st.session_state.pipeline_running = False
if "paused_interrupt" not in st.session_state:
    st.session_state.paused_interrupt = None
if "final_output" not in st.session_state:
    st.session_state.final_output = None

config = {"configurable": {"thread_id": st.session_state.thread_id}}

# -----------------------------------------------------------------------------
# 5. UI Layout: 2 Columns
# -----------------------------------------------------------------------------
col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.subheader("📝 1. Merchant Loan Origination")
    with st.form("merchant_form"):
        merchant_name = st.text_input("Enterprise Name", value="Sharma Chai Junction & Bakers")
        city = st.selectbox("Location", ["Ahmedabad", "Bengaluru", "Jaipur", "Mumbai", "Lucknow", "Kolkata"])
        monthly_sales = st.number_input("Average Monthly Sales (₹)", min_value=10000.0, value=350000.0, step=10000.0)
        cibil_score = st.slider("Merchant CIBIL Score", min_value=300, max_value=900, value=740)
        requested_amount = st.number_input(
            "Working Capital Requested (₹)", 
            min_value=25000.0, 
            value=450000.0, 
            step=25000.0,
            help="Any loan above ₹2,00,000 automatically triggers an RBI Compliance Interrupt."
        )
        
        start_btn = st.form_submit_button("Submit Application to AI Underwriter ", use_container_width=True)
        
    if start_btn:
        st.session_state.final_output = None
        st.session_state.paused_interrupt = None
        
        initial_input = {
            "merchant_name": merchant_name,
            "city": city,
            "monthly_sales": monthly_sales,
            "cibil_score": cibil_score,
            "requested_amount": requested_amount,
            "risk_tier": "",
            "ai_recommendation": "",
            "human_decision": None,
            "final_disbursement_status": ""
        }
        
        with st.spinner("Analyzing credit records and assessing balance-sheet metrics..."):
            # Run graph until it completes or hits an interrupt()
            result = credit_engine.invoke(initial_input, config=config)
            
            # Check if execution paused on an interrupt
            state_snapshot = credit_engine.get_state(config)
            if state_snapshot.tasks and any(task.interrupts for task in state_snapshot.tasks):
                # Extract the payload emitted by interrupt()
                interrupt_packet = state_snapshot.tasks[0].interrupts[0].value
                st.session_state.paused_interrupt = interrupt_packet
                st.rerun()
            else:
                st.session_state.final_output = result
                st.rerun()

with col2:
    st.subheader("⚖️ 2. Underwriting & Human Review Desk")
    
    # State A: Graph is interrupted and waiting for human sign-off
    if st.session_state.paused_interrupt:
        packet = st.session_state.paused_interrupt
        
        st.warning("**EXECUTION HALTED: AGENT AWAITING HUMAN CLEARANCE**")
        
        with st.container(border=True):
            st.markdown(f"### {packet['title']}")
            st.write(f"**Merchant:** {packet['merchant']}")
            st.write(f"**Exposure Requested:** ₹{packet['amount']:,.2f}")
            st.write(f"**Risk Tier:** `{packet['risk_tier']}`")
            st.info(f"**AI Underwriter Assessment:**\n\n{packet['ai_summary']}")
            st.caption(f"Policy Reference: {packet['guideline']}")
            
            st.divider()
            
            officer_name = st.text_input("Reviewing Credit Officer Name", value="Rajesh Mehta (Zonal Head)")
            officer_notes = st.text_area("Officer Assessment Notes", value="Financial health is sound with strong UPI inflows. Approved for initial tranche.")
            
            col_approve, col_reject = st.columns(2)
            
            with col_approve:
                if st.button("Approve & Release Funds", use_container_width=True, type="primary"):
                    human_payload = {
                        "approved": True,
                        "officer_name": officer_name,
                        "notes": officer_notes
                    }
                    with st.spinner("Resuming graph execution with human clearance..."):
                        # Resume the graph using Command(resume=...)
                        resumed_result = credit_engine.invoke(Command(resume=human_payload), config=config)
                        st.session_state.final_output = resumed_result
                        st.session_state.paused_interrupt = None
                        st.rerun()
                        
            with col_reject:
                if st.button("Deny Application", use_container_width=True):
                    human_payload = {
                        "approved": False,
                        "officer_name": officer_name,
                        "notes": officer_notes if officer_notes else "Risk profile outside risk appetite."
                    }
                    with st.spinner("Logging rejection and closing application thread..."):
                        resumed_result = credit_engine.invoke(Command(resume=human_payload), config=config)
                        st.session_state.final_output = resumed_result
                        st.session_state.paused_interrupt = None
                        st.rerun()

    # State B: Application reached final completion
    elif st.session_state.final_output:
        final_state = st.session_state.final_output
        st.success("Workflow Complete!")
        
        with st.container(border=True):
            st.markdown("### Final Lending Settlement")
            st.write(f"**Merchant:** {final_state['merchant_name']}")
            st.write(f"**Assigned Risk Tier:** `{final_state['risk_tier']}`")
            
            if final_state.get("human_decision"):
                st.markdown("**Review Trail:**")
                st.json(final_state["human_decision"])
                
            st.markdown("### Banking Transaction Status")
            if "DISBURSED" in final_state["final_disbursement_status"]:
                st.success(final_state["final_disbursement_status"])
            else:
                st.error(final_state["final_disbursement_status"])
                
        if st.button("Evaluate Another Merchant"):
            st.session_state.final_output = None
            st.session_state.paused_interrupt = None
            st.session_state.thread_id = f"CHAI-TXN-{st.session_state.thread_id.split('-')[-1]}1"
            st.rerun()

    else:
        st.info("Submit an application on the left to see the LangGraph underwriting pipeline in action.")