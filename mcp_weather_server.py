# mcp_weather_server.py — save as a separate file
import asyncio
import httpx
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent

app = Server("weather-tool")

@app.list_tools()
async def list_tools() -> list[Tool]:
    """Advertise which tools this server offers.
    Agents call this at connect time to discover us — no hardcoding."""
    return [Tool(
        name="get_weather",
        description=(
            "Get current weather for a city. "
            "Use for weather, temperature, or forecast questions."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name, e.g. 'Delhi'."}
            },
            "required": ["city"],
        },
    )]

@app.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    """Run whichever tool the agent asked for and return the result."""
    if name == "get_weather":
        city = arguments["city"]
        resp = httpx.get(f"https://wttr.in/{city}?format=3", timeout=10)
        return [TextContent(type="text", text=resp.text.strip())]
    raise ValueError(f"Unknown tool: {name}")

async def main():
    async with stdio_server() as (read, write):
        await app.run(read, write, app.create_initialization_options())

if __name__ == "__main__":
    asyncio.run(main())
