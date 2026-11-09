"""WEDORA — Your Intelligent Wedding Planning Assistant.

Stage 11 Streamlit UI. Wires together every prior stage into one app:
- Sidebar: explicit structured wedding details (feeds Stage 10 session memory).
  Submitting the form runs the Stage 9 LangGraph workflow automatically, so
  the result tabs populate without needing a chat message first.
- Overview / Budget / Catering / Shopping list / Recommendations: result
  panels populated from that run (or from any chat exchange since).
- Chat: the same LangGraph workflow (RAG + tools + budget optimization) for
  follow-up questions or changes, session-memory aware so later messages
  don't need to repeat earlier facts.

No API key is ever displayed — only a boolean "connected" status.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import streamlit as st

from app.common.errors import sanitize_error_message
from app.config.settings import Settings, load_settings
from app.graph.state import WedoraGraphResult
from app.graph.wedora_graph import WedoraPlanningGraph
from app.memory.requirements import WeddingRequirementsMemory
from app.rag.embeddings import EmbeddingService
from app.rag.retriever import Retriever
from app.rag.vector_store import VectorStore
from app.ui.plan_state import extract_latest_tool_results

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

FOOD_PREFERENCE_OPTIONS = [
    "Not set",
    "Vegetarian",
    "Non-vegetarian",
    "Vegan",
    "Mixed (veg + non-veg)",
    "Jain / no onion-garlic",
    "Other",
]

INDIAN_LOCATIONS = [
    "Agra", "Ahmedabad", "Alleppey (Alappuzha)", "Amritsar", "Bangalore",
    "Bhopal", "Bhubaneswar", "Chandigarh", "Chennai", "Coimbatore",
    "Coorg (Kodagu)", "Darjeeling", "Dehradun", "Delhi (NCR)", "Goa",
    "Guwahati", "Hyderabad", "Indore", "Jaipur", "Jim Corbett",
    "Jodhpur", "Kanpur", "Kochi", "Kolkata", "Lucknow", "Ludhiana",
    "Madurai", "Mangalore", "Manali", "Mumbai", "Mysore", "Nagpur",
    "Nashik", "Ooty", "Patna", "Pondicherry (Puducherry)", "Pune",
    "Raipur", "Rajkot", "Ranchi", "Rishikesh", "Shillong", "Shimla",
    "Srinagar", "Surat", "Thiruvananthapuram", "Udaipur", "Vadodara",
    "Varanasi", "Vijayawada", "Visakhapatnam",
]

WEDDING_STYLE_OPTIONS = [
    "Traditional South Indian",
    "Tamil Brahmin",
    "Telugu",
    "Kannada",
    "Malayali / Kerala",
    "Traditional North Indian",
    "Punjabi",
    "Rajasthani (Royal)",
    "Gujarati",
    "Marathi",
    "Bengali",
    "Sindhi",
    "Kashmiri Pandit",
    "Sikh (Anand Karaj)",
    "Christian",
    "Muslim (Nikah)",
    "Parsi",
    "Jain",
    "Interfaith / Fusion",
    "Destination wedding",
    "Beach wedding",
    "Palace / Royal wedding",
    "Minimalist / Intimate",
    "Eco-friendly / Sustainable",
    "Court / Registered marriage",
]

SUGGESTED_QUESTIONS = {
    ":material/payments: Create a budget": (
        "I have 300 guests and a total budget of ₹10 lakh. Create a wedding budget."
    ),
    ":material/celebration: Ceremonies to include": (
        "What ceremonies should I include in a traditional South Indian wedding?"
    ),
    ":material/restaurant: Catering cost": "How much will catering cost for 400 guests?",
    ":material/shopping_cart: Shopping list": "Create a shopping list for my wedding.",
}


PROJECT_ROOT = Path(__file__).resolve().parent


@st.cache_resource(show_spinner="Setting up Wedora...")
def _build_graph(settings: Settings) -> WedoraPlanningGraph:
    persist_dir = PROJECT_ROOT / settings.chroma_persist_dir
    vector_store = VectorStore(persist_dir=persist_dir, collection_name=settings.chroma_collection_name)
    retriever = Retriever(EmbeddingService(settings), vector_store)
    return WedoraPlanningGraph(settings, retriever)


def _reset_session() -> None:
    st.session_state.memory = WeddingRequirementsMemory()
    st.session_state.messages = []
    st.session_state.plan_state = {}
    st.session_state.last_result = None


def _init_session_state() -> None:
    st.session_state.setdefault("memory", WeddingRequirementsMemory())
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("plan_state", {})
    st.session_state.setdefault("last_result", None)


_AUTO_PLAN_REQUEST = (
    "Create a full wedding plan for me based on my wedding details — include the "
    "budget breakdown, catering plan, shopping list, and recommendations."
)


def _render_sidebar(memory: WeddingRequirementsMemory, graph: WedoraPlanningGraph, google_connected: bool) -> None:
    with st.sidebar:
        st.markdown("### :material/celebration: Wedding details")
        st.caption("Fill this in and click Apply — your plan builds automatically.")

        with st.form("wedding_details_form"):
            wedding_date = st.date_input("Wedding date", value=None, key="sb_wedding_date")
            location = st.selectbox(
                "Location",
                options=INDIAN_LOCATIONS,
                index=None,
                key="sb_location",
                placeholder="Choose or type a city",
                accept_new_options=True,
            )
            guest_count = st.number_input("Guest count", min_value=0, step=10, key="sb_guest_count")
            total_budget = st.number_input(
                "Total budget (₹)", min_value=0.0, step=50_000.0, key="sb_total_budget", format="%.0f"
            )
            style = st.selectbox(
                "Wedding style",
                options=WEDDING_STYLE_OPTIONS,
                index=None,
                key="sb_style",
                placeholder="Choose or type a style",
                accept_new_options=True,
            )
            food_choice = st.selectbox("Food preference", FOOD_PREFERENCE_OPTIONS, key="sb_food_preference")
            custom_food = None
            if food_choice == "Other":
                custom_food = st.text_input("Specify food preference", key="sb_food_preference_custom")
            duration_days = st.number_input("Wedding duration (days)", min_value=0, step=1, key="sb_duration_days")

            submitted = st.form_submit_button("Apply details", icon=":material/check:", width="stretch")

        if submitted:
            if food_choice == "Other":
                food_preference = custom_food or None
            elif food_choice != "Not set":
                food_preference = food_choice
            else:
                food_preference = None

            memory.update(
                wedding_date=wedding_date.isoformat() if wedding_date else None,
                location=location or None,
                guest_count=guest_count or None,
                total_budget=total_budget or None,
                style=style or None,
                food_preference=food_preference,
                duration_days=duration_days or None,
            )

            if memory.guest_count or memory.total_budget:
                with st.spinner("Building your plan..."):
                    try:
                        result = graph.run(_AUTO_PLAN_REQUEST, memory=memory)
                        st.session_state.last_result = result
                        st.session_state.plan_state.update(extract_latest_tool_results(result.tool_call_log))
                        st.toast("Wedding plan updated.", icon=":material/check_circle:")
                    except Exception as exc:  # noqa: BLE001 - surface any failure rather than crashing
                        logger.exception("Auto-plan generation failed")
                        st.error(
                            f"Couldn't build the plan: {sanitize_error_message(str(exc))}",
                            icon=":material/error:",
                        )
            else:
                st.toast("Wedding details updated.", icon=":material/check_circle:")

        st.space("small")
        st.button("Reset session", icon=":material/restart_alt:", width="stretch", on_click=_reset_session)

        st.space("small")
        status_icon = ":material/check_circle:" if google_connected else ":material/error:"
        st.caption(f"{status_icon} Google API key: {'configured' if google_connected else 'not configured'}")


def _render_chat_tab(graph: WedoraPlanningGraph, memory: WeddingRequirementsMemory) -> None:
    st.subheader(":material/chat: Chat with Wedora", anchor=False, divider="red")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    prompt = st.chat_input("Tell me about the wedding you're planning...")

    if not st.session_state.messages and not prompt:
        st.caption("New here? Try one of these, or just start typing below.")
        selected = st.pills(
            "Try asking", list(SUGGESTED_QUESTIONS.keys()), label_visibility="collapsed", key="suggestion_pills"
        )
        if selected:
            prompt = SUGGESTED_QUESTIONS[selected]

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            result: WedoraGraphResult | None = None
            with st.spinner("Thinking..."):
                try:
                    result = graph.run(prompt, memory=memory)
                    answer = result.final_response
                except Exception as exc:  # noqa: BLE001 - surface any failure to the chat rather than crashing
                    logger.exception("Wedora planning graph failed")
                    answer = f"Sorry, something went wrong: {sanitize_error_message(str(exc))}"
            st.markdown(answer)

        st.session_state.messages.append({"role": "assistant", "content": answer})
        if result is not None:
            st.session_state.last_result = result
            st.session_state.plan_state.update(extract_latest_tool_results(result.tool_call_log))


def _render_overview_tab(memory: WeddingRequirementsMemory) -> None:
    st.subheader(":material/dashboard: Wedding overview", anchor=False, divider="red")

    with st.container(horizontal=True):
        st.metric("Guest count", memory.guest_count or "Not set", border=True)
        st.metric("Total budget", f"₹{memory.total_budget:,.0f}" if memory.total_budget else "Not set", border=True)
        st.metric("Duration", f"{memory.duration_days} day(s)" if memory.duration_days else "Not set", border=True)
        st.metric("Wedding date", memory.wedding_date or "Not set", border=True)

    with st.container(horizontal=True):
        st.metric("Location", memory.location or "Not set", border=True)
        st.metric("Style", memory.style or "Not set", border=True)
        st.metric("Food preference", memory.food_preference or "Not set", border=True)

    st.space("small")
    with st.container(border=True):
        st.markdown("**Selected options**")
        if memory.selected_options:
            with st.container(horizontal=True):
                for category, value in memory.selected_options.items():
                    st.badge(f"{category}: {value}", icon=":material/check:", color="green")
        else:
            st.caption('Nothing confirmed yet — e.g. say "let\'s go with the Grand Kalyana Mandapam" in chat.')


def _render_budget_tab() -> None:
    st.subheader(":material/payments: Budget breakdown", anchor=False, divider="red")
    budget = st.session_state.plan_state.get("budget")

    if not budget:
        st.info(
            "Fill in your wedding details in the sidebar and click **Apply details** — "
            "the breakdown will appear here automatically.",
            icon=":material/celebration:",
        )
        return

    allocations = budget["allocations"]
    df = pd.DataFrame(allocations)
    df["category"] = df["category"].str.title()
    top = max(allocations, key=lambda a: a["amount"])

    with st.container(horizontal=True):
        st.metric("Total budget", f"₹{budget['total_budget']:,.0f}", border=True)
        st.metric("Largest category", top["category"].title(), f"₹{top['amount']:,.0f}", border=True)
        st.metric("Categories", len(allocations), border=True)

    col1, col2 = st.columns([3, 2])
    with col1:
        with st.container(border=True):
            st.markdown("**Allocation by category**")
            st.bar_chart(
                df, x="category", y="amount", horizontal=True, color="#8B2942",
                x_label="Amount (₹)", y_label=None,
            )
    with col2:
        with st.container(border=True):
            st.markdown("**Details**")
            st.dataframe(
                df,
                column_config={
                    "category": st.column_config.TextColumn("Category"),
                    "amount": st.column_config.NumberColumn("Amount", format="₹%.0f"),
                    "percentage": st.column_config.ProgressColumn(
                        "Share", min_value=0, max_value=100, format="%.0f%%"
                    ),
                },
                hide_index=True,
            )


def _render_catering_tab() -> None:
    st.subheader(":material/restaurant: Catering plan", anchor=False, divider="red")
    catering = st.session_state.plan_state.get("catering")

    if not catering:
        st.info(
            "Fill in your wedding details in the sidebar and click **Apply details** — "
            "the catering plan will appear here automatically.",
            icon=":material/celebration:",
        )
        return

    with st.container(horizontal=True):
        st.metric("Guests", catering["guest_count"], border=True)
        st.metric("Cost per guest", f"₹{catering['cost_per_guest']:,.0f}", border=True)
        st.metric("Total cost", f"₹{catering['total_cost']:,.0f}", border=True)
        st.metric("Cost per event", f"₹{catering['cost_per_event']:,.0f}", border=True)
    st.caption(f"Across {catering['number_of_meal_events']} meal event(s).")


def _render_shopping_list_tab() -> None:
    st.subheader(":material/shopping_cart: Shopping list", anchor=False, divider="red")
    shopping_list = st.session_state.plan_state.get("shopping_list")

    if not shopping_list:
        st.info(
            "Fill in your wedding details in the sidebar and click **Apply details** — "
            "the shopping list will appear here automatically.",
            icon=":material/celebration:",
        )
        return

    df = pd.DataFrame(shopping_list["items"])

    with st.container(horizontal=True):
        st.metric("Total items", int(df["quantity"].sum()), border=True)
        st.metric("Events covered", int(df["event"].nunique()), border=True)
        st.metric("Line items", len(df), border=True)

    with st.container(border=True):
        st.dataframe(
            df,
            column_config={
                "event": st.column_config.TextColumn("Event"),
                "item": st.column_config.TextColumn("Item"),
                "quantity": st.column_config.NumberColumn("Quantity"),
            },
            hide_index=True,
        )


def _render_recommendations_tab() -> None:
    st.subheader(":material/auto_awesome: Recommendations", anchor=False, divider="red")
    result: WedoraGraphResult | None = st.session_state.last_result

    if result is None or not result.final_response:
        st.info(
            "Fill in your wedding details in the sidebar and click **Apply details** — "
            "personalized recommendations will appear here automatically.",
            icon=":material/celebration:",
        )
        return

    with st.container(border=True):
        st.markdown(result.final_response)
        if result.retrieved_knowledge:
            with st.expander("Based on", icon=":material/menu_book:"):
                for item in result.retrieved_knowledge:
                    st.caption(item)


def main() -> None:
    st.set_page_config(page_title="Wedora", page_icon=":material/favorite:", layout="wide")

    try:
        settings = load_settings()
    except RuntimeError as exc:
        st.title("WEDORA", text_alignment="center")
        st.caption("Your Intelligent Wedding Planning Assistant", text_alignment="center")
        st.error(f"Configuration error: {sanitize_error_message(str(exc))}", icon=":material/error:")
        st.stop()
        return

    _init_session_state()
    memory: WeddingRequirementsMemory = st.session_state.memory

    st.title("WEDORA", text_alignment="center")
    st.caption(
        "Your intelligent wedding planning assistant — grounded knowledge, real calculations, zero guesswork.",
        text_alignment="center",
    )

    if st.session_state.last_result is None:
        st.info(
            "**New here?** Fill in your wedding details in the sidebar and click **Apply details** — "
            "Overview, Budget, Catering, Shopping list, and Recommendations build automatically. "
            "Use the Chat tab any time for follow-up questions or changes.",
            icon=":material/lightbulb:",
        )

    try:
        graph = _build_graph(settings)
    except Exception as exc:  # noqa: BLE001 - e.g. vector store/embedding setup failure
        logger.exception("Failed to initialize Wedora")
        st.error(f"Failed to initialize Wedora: {sanitize_error_message(str(exc))}", icon=":material/error:")
        st.stop()
        return

    _render_sidebar(memory, graph, google_connected=True)

    tab_labels = [
        ":material/dashboard: Overview",
        ":material/payments: Budget",
        ":material/restaurant: Catering",
        ":material/shopping_cart: Shopping list",
        ":material/auto_awesome: Recommendations",
        ":material/chat: Chat",
    ]
    (
        overview_tab,
        budget_tab,
        catering_tab,
        shopping_list_tab,
        recommendations_tab,
        chat_tab,
    ) = st.tabs(tab_labels)

    # Render chat FIRST so a new message's tool results land in plan_state
    # before the result tabs below read it — tab content is addressed by
    # container, not by execution order, so Chat still appears last visually.
    with chat_tab:
        _render_chat_tab(graph, memory)
    with overview_tab:
        _render_overview_tab(memory)
    with budget_tab:
        _render_budget_tab()
    with catering_tab:
        _render_catering_tab()
    with shopping_list_tab:
        _render_shopping_list_tab()
    with recommendations_tab:
        _render_recommendations_tab()


if __name__ == "__main__":
    main()
