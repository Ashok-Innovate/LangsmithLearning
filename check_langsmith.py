import os
import uuid
from dotenv import load_dotenv
from langsmith import Client

load_dotenv(override=True)

api_key = os.getenv("LANGSMITH_API_KEY", "").strip()
workspace_id = os.getenv("LANGSMITH_WORKSPACE_ID", "").strip()

print("Checking LangSmith connection...")
print("PAT format:", api_key.startswith("lsv2_pt_"))

try:
    uuid.UUID(workspace_id)
    print("Workspace UUID: Valid")
except (ValueError, AttributeError):
    raise SystemExit("[FAIL] Invalid workspace UUID")

try:
    client = Client(
        api_key=api_key,
        api_url=os.getenv(
            "LANGSMITH_ENDPOINT",
            "https://apac.api.smith.langchain.com"
        ),
        workspace_id=workspace_id
    )

    projects = list(client.list_projects(limit=5))

    print("[PASS] LangSmith connected successfully!")

    for project in projects:
        print("Project:", project.name)

except Exception as e:
    print("[FAIL]", type(e).__name__)
    print(str(e))