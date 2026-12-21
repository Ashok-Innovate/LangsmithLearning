from langchain_openai import ChatOpenAI

try:
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0,
        timeout=30,
        max_retries=2
    )

    response = llm.invoke(
        "What is Python? Explain in one sentence."
    )

    print("SUCCESS!")
    print(response.content)

except Exception as e:
    print("ERROR TYPE:", type(e).__name__)
    print("ERROR MESSAGE:", str(e))
