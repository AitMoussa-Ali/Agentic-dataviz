from fastmcp import FastMCP

mcp = FastMCP("MCP server projet")

@mcp.tool
def hello(name: str) -> str:
    """Greet a user by their name."""
    return f"Hello {name}!"

if __name__ == "__main__":
    mcp.run()