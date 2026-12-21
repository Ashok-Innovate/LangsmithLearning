from langchain_openai import ChatOpenAI

# Step 1: Initialize OpenAI model
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

# Step 2: Define three different prompts
prompts = [
    "What is Python? Explain in 2 sentences.",

    "Explain LangChain with a simple real-world example.",

    "Explain how LangChain and LangSmith work together. "
    "Include their differences, benefits, and a practical example."
]

# Step 3: Send prompts to the AI model
for index, prompt in enumerate(prompts, start=1):

    print(f"\n========== PROMPT {index} ==========")

    print("Question:", prompt)

    try:
        # Call the AI model through LangChain
        response = llm.invoke(prompt)

        # Print AI response
        print("\nAI Answer:")
        print(response.content)

        # Display token usage if available
        usage = response.usage_metadata

        if usage:
            print("\nToken Usage:")
            print("Input Tokens:", usage.get("input_tokens"))
            print("Output Tokens:", usage.get("output_tokens"))
            print("Total Tokens:", usage.get("total_tokens"))

    except Exception as error:
        print("Error:", error)

print("\nAll prompts processed!")
