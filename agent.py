from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
import os
import time

load_dotenv()

print("In agent class")

class MathAgent:
    def __init__(self):
        # LLMs
        self.model="gpt-4o-mini"
        self.max_completion_tokens = 300
        self.llm_openai = ChatOpenAI(
            model=self.model,
            temperature=0.3, 
            max_completion_tokens=self.max_completion_tokens
        )

        # Shared prompt
        self.explain_prompt = PromptTemplate.from_template("""
You are a friendly math teacher explaining to a first grader.

Problem: {input}

Steps:
1. Understand the problem
2. Solve it
3. Explain it simply using small numbers or objects

Final Answer:
""")

        # Build reusable chains
        self.explain_chain = self.explain_prompt | self.llm_openai

        # Question answering prompt
        self.question_prompt = PromptTemplate.from_template("""
            You are a math teacher for a first grader.

            Question: {question}

            Explain the answer in a very simple and friendly way.
            """)

        self.question_chain = self.question_prompt | self.llm_openai

    # ----------------------------
    # Core Math Operations
    # ----------------------------

    # def explain_addition(self, a: int, b: int) -> str:
    #     return self._explain(f"{a} + {b}")

    def explain_addition(self, a: int, b: int):
        start_time = time.time()

        expression = f"{a} + {b}"
        result = a + b

        response = self.explain_chain.invoke({"input": expression})

        end_time = time.time()

        # token usage
        usage = response.response_metadata.get("token_usage", {})

        return {
            "result": result,
            "explanation": response.content,
            "metadata": {
                "operation": "addition",
                "input": expression,
                "model": self.model,
                "tokens": {
                    "input_tokens": usage.get("prompt_tokens"),
                    "output_tokens": usage.get("completion_tokens"),
                    "total_tokens": usage.get("total_tokens")
                },
                "limits": {
                    "max_completion_tokens": self.max_completion_tokens
                },
                "latency_seconds": round(end_time - start_time, 3)
            }
        }

    def explain_subtraction(self, a: int, b: int) -> str:
        return self._explain(f"{a} - {b}")

    def explain_multiplication(self, a: int, b: int) -> str:
        return self._explain(f"{a} * {b}")

    def _explain(self, expression: str) -> str:
        response = self.explain_chain.invoke({"input": expression})
        return response.content

    # ----------------------------
    # General Question Answering
    # ----------------------------

    def answer_math_question(self, question: str) -> str:
        if not self._is_math_related(question):
            return "I can only help with math questions 😊"

        if not self._is_suitable_for_child(question):
            return "That question is a bit too advanced for a first grader."

        response = self.question_chain.invoke({"question": question})
        return response.content

    # ----------------------------
    # Validation Helpers
    # ----------------------------

    def _is_math_related(self, question: str) -> bool:
        keywords = ["add", "subtract", "multiply", "divide", "+", "-", "*", "/", "math"]
        return any(k in question.lower() for k in keywords)

    def _is_suitable_for_child(self, question: str) -> bool:
        advanced = ["algebra", "calculus", "derivative", "integral"]
        return not any(k in question.lower() for k in advanced)