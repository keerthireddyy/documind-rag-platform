from app.evaluation.grounding import grounding_score
from app.evaluation.harness import token_f1


def test_grounded_answer_scores_high():
    context = ["Employees are entitled to 24 days of paid annual leave per year."]
    answer = "Employees get 24 days of paid annual leave per year."
    assert grounding_score(answer, context) >= 0.5


def test_hallucinated_answer_scores_low():
    context = ["The password policy requires 14 character passwords."]
    answer = "Quarterly revenue grew by 300 percent thanks to llama farming."
    assert grounding_score(answer, context) < 0.5


def test_refusal_is_grounded():
    assert grounding_score("I could not find this in the provided documents.", []) == 1.0


def test_token_f1():
    assert token_f1("24 days of annual leave", "24 days of annual leave") == 1.0
    assert token_f1("completely different words", "annual leave entitlement") == 0.0
