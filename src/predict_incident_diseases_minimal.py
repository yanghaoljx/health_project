#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""只用基础协变量评估年龄差速度对5年后结局的增量价值。"""

import os

import predict_incident_diseases as analysis


analysis.OUT_DIR = os.path.join(
    analysis.MODEL_DIR, "incident_disease_5y_minimal"
)


def predictors_for(outcome):
    # 主模型不使用5年指标斜率，也不使用结局相关实验室指标。
    basic = [
        "landmark_age", "male", "smoking", "drinking",
        "体重指数_last", "腰围_last",
    ]
    return {
        "clinical": basic,
        "clinical_plus_age_gap": basic + ["landmark_age_gap"],
        "clinical_plus_velocity": basic + ["landmark_age_gap", "age_gap_velocity"],
    }


analysis.predictors_for = predictors_for
analysis.main()
