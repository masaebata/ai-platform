from collections.abc import Sequence
from typing import Literal
 
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import SystemMessage
from langchain_core.tools import BaseTool
 
from langgraph.graph import (
    END,
    START,
    MessagesState,
    StateGraph,
)
 
from langgraph.prebuilt import ToolNode
 
from langchain_mcp_adapters.client import MultiServerMCPClient
 
 
# =========================================================
# AI Agent IDs
# =========================================================
 
PALOALTO_AGENT_ID = "paloalto-agent"
 
PALOALTO_RAG_AGENT_ID = "paloalto-rag-agent"
 
 
# =========================================================
# MCP Server Definitions
#
# These values mirror the runtime configuration used by app.py.
# The actual runtime URLs can still be overridden by environment
# variables in app.py.
#
# The purpose of keeping the MCP relationship explicit here is
# to make the Agent -> MCP -> Tool relationship clear in source.
# =========================================================
 
PALOALTO_MCP_SERVER_NAME = "paloalto-mcp"
 
RAG_MCP_SERVER_NAME = "rag-mcp"
 
PALOALTO_MCP_URL = "http://paloalto-mcp:8000/mcp"
 
RAG_MCP_URL = "http://rag-mcp:8000/mcp"
 
 
MCP_SERVERS = {
    PALOALTO_MCP_SERVER_NAME: {
        "transport": "http",
        "url": PALOALTO_MCP_URL,
        "purpose": (
            "Read-only access to Palo Alto Networks "
            "device configuration, state, routes, "
            "interfaces, security rules, and threat logs."
        ),
    },
 
    RAG_MCP_SERVER_NAME: {
        "transport": "http",
        "url": RAG_MCP_URL,
        "purpose": (
            "Search Palo Alto Networks TechDocs "
            "stored in the local RAG vector database."
        ),
    },
}
 
 
# =========================================================
# Tool Definitions
#
# These are the actual tool names exposed by the existing
# MCP servers.
# =========================================================
 
PALOALTO_MCP_TOOLS = [
    "get_device_info",
    "get_interfaces",
    "get_routes",
    "get_security_rules",
    "get_threat_logs",
]
 
RAG_MCP_TOOLS = [
    "search_paloalto_docs",
]
 
 
# =========================================================
# Agent Tool Mapping
#
# This explicitly defines which existing Agent can use
# which actual MCP tools.
# =========================================================
 
AGENT_TOOLS = {
    PALOALTO_AGENT_ID: [
        "get_device_info",
        "get_interfaces",
        "get_routes",
        "get_security_rules",
        "get_threat_logs",
    ],
 
    PALOALTO_RAG_AGENT_ID: [
        "get_device_info",
        "get_interfaces",
        "get_routes",
        "get_security_rules",
        "get_threat_logs",
        "search_paloalto_docs",
    ],
}
 
 
# =========================================================
# Agent MCP Mapping
#
# This explicitly defines which MCP servers are associated
# with each real AI Agent.
# =========================================================
 
AGENT_MCP_SERVERS = {
    PALOALTO_AGENT_ID: [
        PALOALTO_MCP_SERVER_NAME,
    ],
 
    PALOALTO_RAG_AGENT_ID: [
        PALOALTO_MCP_SERVER_NAME,
        RAG_MCP_SERVER_NAME,
    ],
}
 
 
# =========================================================
# Agent Skills
#
# These are capabilities / skills provided by the real Agent.
# They are not separate dummy tools.
# =========================================================
 
AGENT_SKILLS = {
    PALOALTO_AGENT_ID: [
        "palo_alto_device_inspection",
        "interface_inspection",
        "routing_table_inspection",
        "security_policy_inspection",
        "threat_log_inspection",
        "read_only_network_operations",
    ],
 
    PALOALTO_RAG_AGENT_ID: [
        "palo_alto_device_inspection",
        "interface_inspection",
        "routing_table_inspection",
        "security_policy_inspection",
        "threat_log_inspection",
        "palo_alto_techdocs_search",
        "rag_document_retrieval",
        "configuration_and_document_comparison",
        "read_only_network_operations",
    ],
}
 
 
# =========================================================
# Agent Metadata
#
# This keeps the relationship between Agent, Framework,
# MCP servers, Tools, Skills, and Model behavior explicit.
# =========================================================
 
AGENT_METADATA = {
    PALOALTO_AGENT_ID: {
        "framework": "LangGraph",
        "graph_type": "StateGraph",
        "tool_runtime": "ToolNode",
        "mcp_client": "MultiServerMCPClient",
        "mcp_servers": AGENT_MCP_SERVERS[
            PALOALTO_AGENT_ID
        ],
        "tools": AGENT_TOOLS[
            PALOALTO_AGENT_ID
        ],
        "skills": AGENT_SKILLS[
            PALOALTO_AGENT_ID
        ],
        "operation_mode": "read-only",
    },
 
    PALOALTO_RAG_AGENT_ID: {
        "framework": "LangGraph",
        "graph_type": "StateGraph",
        "tool_runtime": "ToolNode",
        "mcp_client": "MultiServerMCPClient",
        "mcp_servers": AGENT_MCP_SERVERS[
            PALOALTO_RAG_AGENT_ID
        ],
        "tools": AGENT_TOOLS[
            PALOALTO_RAG_AGENT_ID
        ],
        "skills": AGENT_SKILLS[
            PALOALTO_RAG_AGENT_ID
        ],
        "operation_mode": "read-only",
    },
}
 
 
# =========================================================
# Validation Helpers
# =========================================================
 
def validate_agent_configuration(
    agent_name: str,
    tools: Sequence[BaseTool],
) -> None:
    """
    Validate that the runtime tools match the declared
    tool configuration for the selected existing Agent.
    """
 
    if agent_name not in AGENT_METADATA:
        raise ValueError(
            f"Unknown agent: {agent_name}"
        )
 
    if not tools:
        raise ValueError(
            f"{agent_name}: at least one tool is required"
        )
 
    expected_tools = set(
        AGENT_TOOLS[
            agent_name
        ]
    )
 
    actual_tools = {
        tool.name
        for tool in tools
    }
 
    missing_tools = (
        expected_tools
        - actual_tools
    )
 
    if missing_tools:
        raise ValueError(
            f"{agent_name}: missing expected tools: "
            f"{sorted(missing_tools)}"
        )
 
 
# =========================================================
# Agent Graph Builder
# =========================================================
 
def build_agent_graph(
    *,
    agent_name: str,
    model: BaseChatModel,
    tools: Sequence[BaseTool],
    system_prompt: str,
):
    """
    Build the actual LangGraph workflow used by the existing
    paloalto-agent or paloalto-rag-agent.
 
    Agent relationships:
 
        paloalto-agent
            |
            +--> Palo Alto MCP
                    |
                    +--> get_device_info
                    +--> get_interfaces
                    +--> get_routes
                    +--> get_security_rules
                    +--> get_threat_logs
 
        paloalto-rag-agent
            |
            +--> Palo Alto MCP
            |       |
            |       +--> get_device_info
            |       +--> get_interfaces
            |       +--> get_routes
            |       +--> get_security_rules
            |       +--> get_threat_logs
            |
            +--> RAG MCP
                    |
                    +--> search_paloalto_docs
 
    LangGraph workflow:
 
        START
          |
          v
        agent
          |
          +---- tool call ----> tools
          |                      |
          |                      v
          +<---------------------+
          |
          +---- no tool call ---> END
 
    The Agent, Tool, Skill, MCP, and LangGraph relationships
    are intentionally explicit in this module so static analysis
    can identify the actual AI Agent architecture.
    """
 
    validate_agent_configuration(
        agent_name,
        tools,
    )
 
    agent_metadata = (
        AGENT_METADATA[
            agent_name
        ]
    )
 
    # The existing MCP tools are bound directly to the LLM.
    # No dummy tool is added.
    bound_model = model.bind_tools(
        list(tools)
    )
 
    async def call_model(
        state: MessagesState,
    ) -> dict:
        """
        Execute the LLM node for the selected existing Agent.
 
        The LLM receives the Agent's system prompt and can
        select one of the MCP-derived tools registered through
        ToolNode.
        """
 
        messages = [
            SystemMessage(
                content=system_prompt
            ),
            *state["messages"],
        ]
 
        response = await (
            bound_model.ainvoke(
                messages
            )
        )
 
        return {
            "messages": [
                response
            ]
        }
 
    def should_continue(
        state: MessagesState,
    ) -> Literal[
        "tools",
        "__end__",
    ]:
        """
        Continue to the ToolNode when the Agent's LLM
        requests an MCP-derived tool.
 
        Finish the Agent workflow when no tool call exists.
        """
 
        messages = (
            state["messages"]
        )
 
        if not messages:
            return END
 
        last_message = (
            messages[-1]
        )
 
        tool_calls = getattr(
            last_message,
            "tool_calls",
            None,
        )
 
        if tool_calls:
            return "tools"
 
        return END
 
    # =====================================================
    # LangGraph StateGraph
    # =====================================================
 
    graph = StateGraph(
        MessagesState
    )
 
    # LLM Agent node
    graph.add_node(
        "agent",
        call_model,
    )
 
    # ToolNode executes the real MCP tools loaded by
    # MultiServerMCPClient in app.py.
    graph.add_node(
        "tools",
        ToolNode(
            list(tools)
        ),
    )
 
    graph.add_edge(
        START,
        "agent",
    )
 
    graph.add_conditional_edges(
        "agent",
        should_continue,
        {
            "tools": "tools",
            END: END,
        },
    )
 
    graph.add_edge(
        "tools",
        "agent",
    )
 
    compiled_graph = (
        graph.compile()
    )
 
    # =====================================================
    # Explicit Agent Metadata
    # =====================================================
 
    compiled_graph.name = (
        agent_name
    )
 
    compiled_graph.agent_name = (
        agent_name
    )
 
    compiled_graph.agent_framework = (
        "LangGraph"
    )
 
    compiled_graph.agent_graph_type = (
        "StateGraph"
    )
 
    compiled_graph.agent_tool_runtime = (
        "ToolNode"
    )
 
    compiled_graph.agent_mcp_client = (
        "MultiServerMCPClient"
    )
 
    compiled_graph.agent_mcp_servers = (
        agent_metadata[
            "mcp_servers"
        ]
    )
 
    compiled_graph.agent_tools = (
        agent_metadata[
            "tools"
        ]
    )
 
    compiled_graph.agent_skills = (
        agent_metadata[
            "skills"
        ]
    )
 
    compiled_graph.agent_operation_mode = (
        "read-only"
    )
 
    return compiled_graph