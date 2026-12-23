"""Seven-system input dictionary in model order.

A dagger denotes a provisional unit. No unit conversion is performed.
Missing measurements and measured zeros are distinct inputs.
"""

_GROUPS = {
    "metabolic": [
        ("glucose", "葡萄糖", "Glucose", "mmol/L"),
        ("hba1c", "糖化血红蛋白A1c", "HbA1c", "%"),
        ("glycated_albumin", "糖化白蛋白", "Glycated albumin", "Unknown"),
        ("ga_pct", "糖化白蛋白值(GA)", "Glycated albumin (GA)", "%"),
        ("triglycerides", "甘油三脂", "Triglycerides", "mmol/L"),
        ("cholesterol", "胆固醇", "Total cholesterol", "mmol/L"),
        ("ldl", "低密度脂蛋白", "LDL cholesterol", "mmol/L"),
        ("hdl", "高密度脂蛋白", "HDL cholesterol", "mmol/L"),
        ("tsh", "促甲状腺刺激激素", "TSH", "mIU/L†"),
        ("ft3", "游离三碘甲状腺原氨酸", "Free T3", "pmol/L†"),
        ("ft4", "游离甲状腺素", "Free T4", "pmol/L†"),
        ("t3", "三碘甲状腺原氨酸", "Total T3", "nmol/L†"),
        ("t4", "甲状腺素", "Total T4", "nmol/L†"),
    ],
    "cardiovascular": [
        ("sbp", "收缩压", "Systolic blood pressure", "mmHg"),
        ("dbp", "舒张压", "Diastolic blood pressure", "mmHg"),
        ("heart_rate", "心率", "Heart rate", "beats/min†"),
        ("hcy", "同型半胱氨酸(Hcy)", "Homocysteine", "µmol/L†"),
        ("ck", "肌酸激酶", "Creatine kinase", "U/L†"),
        ("hbdh", "羟丁酸脱氢酶", "α-HBDH", "U/L†"),
    ],
    "kidney": [
        ("creatinine", "肌酐", "Creatinine", "µmol/L"),
        ("cystatin_c", "胱抑素C", "Cystatin C", "mg/L†"),
        ("urea", "尿素", "Urea", "mmol/L†"),
        ("uric_acid", "尿酸", "Uric acid", "µmol/L"),
        ("urine_sg", "比重", "Urine specific gravity", ""),
        ("urine_ph", "酸碱度", "Urine pH", ""),
        ("urine_conductivity", "电导率", "Urine conductivity", "mS/cm†"),
        ("urine_epithelial", "上皮细胞", "Urinary epithelial cells", "per µL†"),
        ("urine_path_casts", "病理管型", "Pathological casts", "per µL†"),
        ("urine_casts", "管型", "Urinary casts", "per µL†"),
        ("urine_rbc", "红细胞", "Urinary red blood cells", "per µL†"),
        ("urine_wbc", "白细胞", "Urinary white blood cells", "per µL†"),
        ("urine_bacteria", "细菌", "Urinary bacteria", "per µL†"),
    ],
    "liver": [
        ("alt", "丙氨酸氨基转移酶", "ALT", "U/L"),
        ("ast", "门冬氨酸氨转移酶", "AST", "U/L"),
        ("ast_alt", "AST/ALT", "AST/ALT ratio", ""),
        ("ggt", "谷氨酰转肽酶", "GGT", "U/L†"),
        ("alp", "碱性磷酸酶", "Alkaline phosphatase", "U/L†"),
        ("bilirubin_total", "总胆红素", "Total bilirubin", "µmol/L†"),
        ("bilirubin_direct", "直接胆红素", "Direct bilirubin", "µmol/L†"),
        ("bilirubin_indirect", "间接胆红素", "Indirect bilirubin", "µmol/L†"),
        ("total_protein", "总蛋白", "Total protein", "g/L†"),
        ("albumin", "白蛋白", "Albumin", "g/L"),
        ("globulin", "球蛋白", "Globulin", "g/L†"),
        ("ag_ratio", "白球比例", "Albumin/globulin ratio", ""),
    ],
    "inflammation": [
        ("wbc", "白细胞计数", "White blood cell count", "×10⁹/L"),
        ("neutrophil_pct", "中性分叶核粒细胞百分率", "Neutrophils", "%"),
        ("neutrophil_count", "中性分叶核粒细胞绝对值", "Neutrophil count", "×10⁹/L†"),
        ("lymphocyte_pct", "淋巴细胞百分率", "Lymphocytes", "%"),
        ("lymphocyte_count", "淋巴细胞绝对值", "Lymphocyte count", "×10⁹/L†"),
        ("monocyte_pct", "单核细胞百分率", "Monocytes", "%"),
        ("monocyte_count", "单核细胞绝对值", "Monocyte count", "×10⁹/L†"),
        ("eosinophil_pct", "嗜酸性粒细胞百分率", "Eosinophils", "%"),
        ("eosinophil_count", "嗜酸细胞绝对值", "Eosinophil count", "×10⁹/L†"),
        ("basophil_pct", "嗜碱性粒细胞百分率", "Basophils", "%"),
        ("basophil_count", "嗜碱细胞绝对值", "Basophil count", "×10⁹/L†"),
    ],
    "hematology": [
        ("rbc", "红细胞计数", "Red blood cell count", "×10¹²/L†"),
        ("hemoglobin", "血红蛋白", "Hemoglobin", "g/L"),
        ("hematocrit", "红细胞压积", "Hematocrit", "L/L†"),
        ("mcv", "平均红细胞体积", "MCV", "fL†"),
        ("mch", "平均红细胞HGB含量", "MCH", "pg†"),
        ("mchc", "平均红细胞HGB浓度", "MCHC", "g/L†"),
        ("rdw_cv", "RBC分布宽度CV", "RDW-CV", "%†"),
        ("rdw_sd", "RBC分布宽度SD", "RDW-SD", "fL†"),
        ("platelets", "血小板计数", "Platelet count", "×10⁹/L"),
    ],
    "body_function": [
        ("height", "身高", "Height", "cm†"),
        ("weight", "体重", "Weight", "kg†"),
        ("bmi", "体重指数", "Body mass index", "kg/m²"),
        ("waist", "腰围", "Waist circumference", "cm"),
        ("hip", "臀围", "Hip circumference", "cm†"),
        ("whr", "腰臀比", "Waist-to-hip ratio", ""),
    ],
}
FIELDS = [
    dict(key=key, feature=feature, label=label, unit=unit, group=group)
    for group, members in _GROUPS.items()
    for key, feature, label, unit in members
]

GROUPS = {
    name: [i for i, field in enumerate(FIELDS) if field['group'] == name]
    for name in _GROUPS
}
