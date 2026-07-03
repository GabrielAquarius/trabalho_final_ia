from itertools import product

from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination


ESTADOS = {
    "Febre": ["ausente", "moderada", "alta"],
    "Saturacao_O2": ["normal", "reduzida", "critica"],
    "Pressao_Arterial": ["normal", "alterada", "critica"],
    "Frequencia_Cardiaca": ["normal", "alterada", "critica"],
    "Nivel_Dor": ["leve", "moderada", "intensa"],             
    "Idade_Doenca_Cronica": ["baixo_risco", "alto_risco"],
    "Gravidade": ["baixa", "media", "alta"],
}


def construir_rede() -> DiscreteBayesianNetwork:
    modelo = DiscreteBayesianNetwork([
        ("Febre", "Gravidade"),
        ("Saturacao_O2", "Gravidade"),
        ("Pressao_Arterial", "Gravidade"),
        ("Frequencia_Cardiaca", "Gravidade"),
        ("Nivel_Dor", "Gravidade"),
        ("Idade_Doenca_Cronica", "Gravidade"),
    ])

    cpd_febre = TabularCPD("Febre", 3, [[0.6], [0.3], [0.1]],
                            state_names={"Febre": ESTADOS["Febre"]})

    cpd_sat = TabularCPD("Saturacao_O2", 3, [[0.75], [0.18], [0.07]],
                          state_names={"Saturacao_O2": ESTADOS["Saturacao_O2"]})

    cpd_pa = TabularCPD("Pressao_Arterial", 3, [[0.7], [0.22], [0.08]],
                         state_names={"Pressao_Arterial": ESTADOS["Pressao_Arterial"]})

    cpd_fc = TabularCPD("Frequencia_Cardiaca", 3, [[0.65], [0.25], [0.10]],
                         state_names={"Frequencia_Cardiaca": ESTADOS["Frequencia_Cardiaca"]})

    cpd_dor = TabularCPD("Nivel_Dor", 3, [[0.4], [0.4], [0.2]],
                          state_names={"Nivel_Dor": ESTADOS["Nivel_Dor"]})

    cpd_idade = TabularCPD("Idade_Doenca_Cronica", 2, [[0.6], [0.4]],
                            state_names={"Idade_Doenca_Cronica": ESTADOS["Idade_Doenca_Cronica"]})

    cpd_gravidade = _construir_cpt_gravidade()

    modelo.add_cpds(cpd_febre, cpd_sat, cpd_pa, cpd_fc, cpd_dor, cpd_idade, cpd_gravidade)
    assert modelo.check_model(), "Rede bayesiana inconsistente."
    return modelo


def _score_evidencia(febre, sat, pa, fc, dor, idade) -> float:
    pesos = {
        "Febre": {"ausente": 0, "moderada": 1, "alta": 2},
        "Saturacao_O2": {"normal": 0, "reduzida": 2, "critica": 4},
        "Pressao_Arterial": {"normal": 0, "alterada": 1, "critica": 3},
        "Frequencia_Cardiaca": {"normal": 0, "alterada": 1, "critica": 3},
        "Nivel_Dor": {"leve": 0, "moderada": 1, "intensa": 2},
        "Idade_Doenca_Cronica": {"baixo_risco": 0, "alto_risco": 2},
    }
    total = (pesos["Febre"][febre] + pesos["Saturacao_O2"][sat] +
             pesos["Pressao_Arterial"][pa] + pesos["Frequencia_Cardiaca"][fc] +
             pesos["Nivel_Dor"][dor] + pesos["Idade_Doenca_Cronica"][idade])
    return total


def _construir_cpt_gravidade() -> TabularCPD:
    pais = ["Febre", "Saturacao_O2", "Pressao_Arterial",
            "Frequencia_Cardiaca", "Nivel_Dor", "Idade_Doenca_Cronica"]
    combinacoes = list(product(*[ESTADOS[p] for p in pais]))

    max_score = 16.0
    colunas_baixa, colunas_media, colunas_alta = [], [], []

    for combo in combinacoes:
        score = _score_evidencia(*combo)
        frac = score / max_score

        p_alta = min(0.95, max(0.02, frac ** 1.3))
        p_baixa = min(0.95, max(0.02, (1 - frac) ** 1.3))
        
        p_baixa, p_alta = _normaliza_par(p_baixa, p_alta)
        p_media = max(0.03, 1 - p_baixa - p_alta)
        p_baixa, p_media, p_alta = _normaliza_tri(p_baixa, p_media, p_alta)

        colunas_baixa.append(p_baixa)
        colunas_media.append(p_media)
        colunas_alta.append(p_alta)

    valores = [colunas_baixa, colunas_media, colunas_alta]

    return TabularCPD(
        variable="Gravidade",
        variable_card=3,
        values=valores,
        evidence=pais,
        evidence_card=[3, 3, 3, 3, 3, 2],
        state_names={**{p: ESTADOS[p] for p in pais}, "Gravidade": ESTADOS["Gravidade"]},
    )


def _normaliza_par(a, b):
    s = a + b
    if s > 1:
        return a / s * 0.97, b / s * 0.97
    return a, b


def _normaliza_tri(a, b, c):
    s = a + b + c
    return a / s, b / s, c / s

class TriagemBayesiana:
    def __init__(self):
        self.modelo = construir_rede()
        self.infer = VariableElimination(self.modelo)

    def inferir_gravidade(self, evidencias: dict) -> dict:
        evidencias_validas = {k: v for k, v in evidencias.items() if k in ESTADOS and k != "Gravidade"}
        resultado = self.infer.query(variables=["Gravidade"], evidence=evidencias_validas, show_progress=False)
        return dict(zip(resultado.state_names["Gravidade"], resultado.values))


if __name__ == "__main__":
    triagem = TriagemBayesiana()

    paciente_exemplo = {
        "Febre": "alta",
        "Saturacao_O2": "critica",
        "Pressao_Arterial": "alterada",
        "Nivel_Dor": "intensa",
        "Idade_Doenca_Cronica": "alto_risco",
    }

    resultado = triagem.inferir_gravidade(paciente_exemplo)
    print("P(Gravidade | evidências do paciente):")
    for estado, p in resultado.items():
        print(f"  {estado:8s}: {p:.3f}")
