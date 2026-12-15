"""Multi-agent project planner. Run:  python planner.py"""

import time

import litellm
from crewai import LLM, Agent, Crew, Task
from dotenv import load_dotenv

load_dotenv()  # reads GROQ_API_KEY from the .env file

# One model for every agent. max_tokens keeps answers short for the free plan.
llm = LLM(model="groq/openai/gpt-oss-120b", max_tokens=3000)

MAX_TRIES = 5


def ask(role, instructions, prompt, expected, output_pydantic=None):
    """Run one agent on one job and return its answer.

    If Groq says "too many requests" we wait and try again (30s, 60s, 90s ...).
    With output_pydantic the answer comes back as that structured object.
    """
    agent = Agent(role=role, goal=instructions, backstory=f"You are an expert {role}.", llm=llm)
    task = Task(description=prompt, expected_output=expected, agent=agent, output_pydantic=output_pydantic)
    crew = Crew(agents=[agent], tasks=[task])

    for attempt in range(1, MAX_TRIES + 1):
        try:
            result = crew.kickoff()
            return result.pydantic if output_pydantic else result.raw
        except litellm.RateLimitError:
            if attempt == MAX_TRIES:
                raise
            wait = 30 * attempt
            print(f"  Rate limit hit. Waiting {wait}s then retrying ({attempt}/{MAX_TRIES})...")
            time.sleep(wait)


if __name__ == "__main__":
    print(ask("Greeter", "Say hello.", "Reply with the single word: hello", "One word"))
