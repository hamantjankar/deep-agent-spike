"""Shell Deep Agent on AWS Bedrock.

Creates a minimal agent with create_deep_agent and runs it once with a test prompt.
AWS credentials come from the standard boto3 chain (for example the default profile).
"""
from deepagents import create_deep_agent
from langchain_aws import ChatBedrockConverse

MODEL_ID = "us.anthropic.claude-opus-5-5"
REGION = "us-east-1"

model = ChatBedrockConverse(model=MODEL_ID, region_name=REGION, max_tokens=2000)

agent = create_deep_agent(
    model=model,
    system_prompt="You are a helpful assistant. Keep answers short.",
)

if __name__ == "__main__":
    result = agent.invoke(
        {"messages": [("user", "In one sentence, what is a Deep Agent?")]}
    )
    print(result["messages"][-1].text)
