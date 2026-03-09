# fusion/fusion_engine.py

WEIGHTS = {
    "image": 0.30,
    "audio": 0.15,
    "nlp": 0.25,
    "ingredients": 0.30
}

def nlp_to_score(label, confidence):
    if label == "adulterated":
        return confidence
    elif label == "processed":
        return confidence * 0.7
    elif label == "safe":
        return 0.2
    else:
        return 0.4

def ingredient_risk_score(ingredients_risk):
    if not ingredients_risk:
        return 0.3

    score_map = {
        "Low": 0.2,
        "Moderate": 0.6,
        "High": 0.9
    }

    scores = [score_map[risk] for risk in ingredients_risk.values()]
    return sum(scores) / len(scores)


def fuse_results(
    image_score,
    audio_score,
    nlp_label,
    nlp_confidence,
    ingredients_risk
):
    nlp_score = nlp_to_score(nlp_label, nlp_confidence)
    ingredient_score = ingredient_risk_score(ingredients_risk)

    final_score = (
        image_score * WEIGHTS["image"] +
        audio_score * WEIGHTS["audio"] +
        nlp_score * WEIGHTS["nlp"] +
        ingredient_score * WEIGHTS["ingredients"]
    )

    final_score = round(final_score * 100, 2)

    if final_score >= 75:
        category = "HIGH RISK"
        lab_required = True
    elif final_score >= 50:
        category = "MODERATE RISK"
        lab_required = True
    else:
        category = "LOW RISK"
        lab_required = False

    return {
        "final_risk_score": final_score,
        "risk_category": category,
        "lab_test_required": lab_required
    }
