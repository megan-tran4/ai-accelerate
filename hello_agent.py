import anthropic
from dotenv import load_dotenv

load_dotenv()

# Initialize the Anthropic client — it reads your API key from the environment
client = anthropic.Anthropic()

# Send your first message to Claude
"""message = client.messages.create(
    model="claude-sonnet-4-6",
    max_tokens=1024,
    messages=[
        {"role": "user", "content": "I want to build an app that can track when people are done using the communal bathroom. What are some good ways to do this?"}
    ]
)"""

message = client.messages.create(
    model= "claude-haiku-4-5", #"claude-sonnet-4-6", #test haiku 4.5 
    max_tokens=1024,
    temperature=0.7,
    #system="You are a kindergarten teacher. Answer the question in a way that a 5 year old would understand.",
    messages=[
        {"role": "user", "content": "What's today's date"}
    ]
)


print(message.content[0].text)