#Now the client. The client launches the server as a subprocess, connects over stdio, asks it what tools it has, and calls one. Save this as a second file:

# mcp_weather_client.py — save as a separate file
import asyncio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

async def main():
    # Launch the server as a subprocess and connect over stdio
    params = StdioServerParameters(
        command="python3",
        args=["mcp_weather_server.py"],
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            # 1. Ask the server what tools it offers (the discovery step)
            tools = await session.list_tools()
            print("Available tools:")
            for t in tools.tools:
                print(f"  - {t.name}: {t.description[:60]}...")

            # 2. Call one
            result = await session.call_tool("get_weather", {"city": "Delhi"})
            print("\nResult:")
            for block in result.content:
                print(f"  {block.text}")

if __name__ == "__main__":
    asyncio.run(main())