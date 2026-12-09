import operator
from typing import TypedDict, Annotated, Literal
from langgraph.graph import StateGraph, START, END


# 1. Define a Complex State with a Reducer
# We use Annotated and operator.add to append to the 'feedback' list instead of overwriting it.
class ComplexState(TypedDict):
    topic: str
    draft: str
    iterations: int
    feedback: Annotated[list[str], operator.add]
    status: str


# 2. Define the Nodes
def initialize_research(state: ComplexState):
    """Sets up the initial state."""
    return {
        "draft": "",
        "iterations": 0,
        "status": "researching",
        "feedback": [],
        "topic": "zebi",
    }


def draft_content(state: ComplexState):
    """Creates the initial draft based on the topic."""
    return {
        "draft": f"Initial rough draft about {state['topic']}.",
        "status": "drafted",
    }


def review_content(state: ComplexState):
    """
    Simulates a reviewer checking the draft.
    It intentionally rejects the draft twice before approving it to test cycles.
    """
    current_iters = state.get("iterations", 0)

    if current_iters < 2:
        return {
            # Note: Because of `operator.add` in the state, returning a list appends it!
            "feedback": [f"Round {current_iters + 1} failure: Needs more detail."],
            "status": "rejected",
            "iterations": current_iters + 1,
        }
    else:
        return {
            "feedback": ["Round 3 success: Looks perfect! Approved."],
            "status": "approved",
        }


def fix_errors(state: ComplexState):
    """Applies feedback to refine the draft."""
    latest_feedback = state["feedback"][-1] if state["feedback"] else "none"
    return {
        "draft": state["draft"] + f" -> [Fixed based on: {latest_feedback}]",
        "status": "refining",
    }


def finalize(state: ComplexState):
    """Formats the final output."""
    return {
        "status": "completed",
        "draft": f"--- FINAL VERSION ---\n{state['draft'].upper()}",
    }


# 3. Define the Conditional Routing Logic
def route_review(state: ComplexState) -> Literal["fix_errors", "finalize"]:
    """Decides where to go based on the review status."""
    if state["status"] == "approved":
        return "finalize_cond"
    return "fix_errors"


# 4. Build the Complex Graph
builder = StateGraph(ComplexState)

# Add all nodes
builder.add_node("initialize", initialize_research)
builder.add_node("draft", draft_content)
builder.add_node("review", review_content)
builder.add_node("fix_nodename", fix_errors)
builder.add_node("finalize", finalize)

# Define standard linear edges
builder.add_edge(START, "initialize")
builder.add_edge("initialize", "draft")
builder.add_edge("draft", "review")

# Define conditional edges (The complex part)
builder.add_conditional_edges(
    "review",  # Node that triggers the condition
    route_review,  # The function deciding the path
    {
        "fix_errors": "fix_nodename",
        "finalize_cond": "finalize",
    },  # Map returned strings to node names
)

# Close the loop
builder.add_edge("fix_nodename", "review")  # This creates the cycle!
builder.add_edge("finalize", END)

# 5. Compile the Graph
graph = builder.compile()

# Initial state for the debugger
initial_state = {
    "topic": "LangGraph Advanced Routing",
    "draft": "",
    "iterations": 0,
    "feedback": [],
    "status": "pending",
}

# Mount it to your custom debugger API
