from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
import os
import json
from dotenv import load_dotenv
import time

load_dotenv()


class JudgeAgent:
    def __init__(self):
        self.model="gpt-4o-mini"
        # self.max_completion_tokens=300,
        self.llm = ChatOpenAI(
            model=self.model,
            temperature=0,
            # max_completion_tokens=self.max_completion_tokens,
            api_key=os.getenv("OPENAI_API_KEY")
        )

        self.prompt = PromptTemplate.from_template(
        """
            You are an expert evaluator of math explanations for first graders.

            Evaluate the following explanation using the rubric below.

            EXPLANATION:
            {explanation}

            RUBRIC:

            Criterion 1: Age Appropriateness (1–5)
            Criterion 2: Playful Engagement (1–5)
            Criterion 3: Example Consistency (1–5)
            Criterion 4: Clarity (1–5)

            Return STRICT JSON:

            {{
            "age_appropriateness": score,
            "playful_engagement": score,
            "example_consistency": score,
            "clarity": score,
            "total": total_score,
            "verdict": "PASS or NEEDS IMPROVEMENT",
            "feedback": "short explanation"
            }}"""
        )

        self.chain = self.prompt | self.llm

    def evaluate(self, explanation: str):
        start_time = time.time()
        response = self.chain.invoke({"explanation": explanation})
        end_time = time.time()
        usage = response.response_metadata.get("token_usage", {})
        return {
            "evaluation": json.loads(response.content),
            "metadata": {
                "model": self.model,
                "latency_seconds": round(end_time - start_time),
                "tokens": {
                    "input_tokens": usage.get("prompt_tokens"),
                    "output_tokens": usage.get("completion_tokens"),
                    "total_tokens": usage.get("total_tokens"),
                },
                # "limits": {
                #     "max_completion_tokens": self.max_completion_tokens
                # }
            }
        }
        # return json.loads(response.content)
        #return response.content
    
    def evaluating(self, explanation: str):
        response = self.chain.invoke({"explanation": explanation})
        return json.loads(response.content)