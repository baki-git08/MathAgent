from fastapi import APIRouter
from pydantic import BaseModel
from agent import MathAgent
from judge_agent import JudgeAgent

router = APIRouter()
agent = MathAgent()
judge = JudgeAgent()

print("WORKING.....")


# ----------------------------
# Request Models
# ----------------------------

class TwoNumbers(BaseModel):
    a: int
    b: int


class Question(BaseModel):
    question: str


# ----------------------------
# Routes
# ----------------------------

@router.post("/addition")
async def addition(a: int, b: int):
    # result = a + b
    result = agent.explain_addition(a, b)
    evaluation = judge.evaluate(result["explanation"])
    return {
        "result": result,
        "evaluation": evaluation
    }



@router.post("/subtraction")
async def subtraction(data: TwoNumbers):
    result = data.a - data.b
    explanation = agent.explain_subtraction(data.a, data.b)

    return {
        "result": result,
        "explanation": explanation
    }


@router.post("/multiplication")
async def multiplication(data: TwoNumbers):
    result = data.a * data.b
    explanation = agent.explain_multiplication(data.a, data.b)

    return {
        "result": result,
        "explanation": explanation
    }


@router.post("/ask")
async def ask_question(data: Question):
    answer = agent.answer_math_question(data.question)

    return {
        "answer": answer
    }