import random
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from bayesian_network import TriagemBayesiana, ESTADOS
from astar_scheduler import (
    Paciente, AgendadorAStar, risco_linear, risco_exponencial,
    ordem_fifo, ordem_gulosa, calcular_risco_total,
)


def gerar_sintomas_aleatorios(rng: random.Random) -> dict:
    return {
        "Febre": rng.choice(ESTADOS["Febre"]),
        "Saturacao_O2": rng.choice(ESTADOS["Saturacao_O2"]),
        "Pressao_Arterial": rng.choice(ESTADOS["Pressao_Arterial"]),
        "Frequencia_Cardiaca": rng.choice(ESTADOS["Frequencia_Cardiaca"]),
        "Nivel_Dor": rng.choice(ESTADOS["Nivel_Dor"]),
        "Idade_Doenca_Cronica": rng.choice(ESTADOS["Idade_Doenca_Cronica"]),
    }


def gerar_fila_pacientes(n: int, triagem: TriagemBayesiana, seed: int = 42) -> dict:
    rng = random.Random(seed)
    pacientes = {}
    for i in range(n):
        sintomas = gerar_sintomas_aleatorios(rng)
        distribuicao = triagem.inferir_gravidade(sintomas)
        p_grave = distribuicao["alta"]

        pid = f"P{i+1:02d}"
        pacientes[pid] = Paciente(
            id=pid,
            nome=f"Paciente {i+1}",
            p_grave=p_grave,
            tempo_espera=rng.uniform(0, 40),
            tempo_atendimento=rng.uniform(5, 15),
        )
    return pacientes


def rodar_experimento(pacientes: dict, funcao_risco=risco_linear, rotulo: str = "") -> dict:
    resultados = {}

    ordem_f = ordem_fifo(pacientes)
    resultados["FIFO"] = calcular_risco_total(ordem_f, pacientes, funcao_risco)

    ordem_g = ordem_gulosa(pacientes)
    resultados["Gulosa"] = calcular_risco_total(ordem_g, pacientes, funcao_risco)

    agendador = AgendadorAStar(pacientes.values(), funcao_risco=funcao_risco)
    saida_astar = agendador.buscar()
    print("expansões:", saida_astar["expansoes"], "de", agendador.max_expansoes)
    resultados["A*"] = saida_astar["risco_acumulado_total"]

    print(f"\n=== Cenário: {rotulo} ({len(pacientes)} pacientes) ===")
    for estrategia, risco in resultados.items():
        print(f"  {estrategia:8s}: risco acumulado total = {risco:.2f}")

    melhor = min(resultados, key=resultados.get)
    print(f"  -> Melhor estratégia: {melhor}")
    if melhor != "A*":
        print("[ATENÇÃO] A* não obteve o menor risco - revisar modelagem "
              "(heurística, custo de ação ou possível fallback guloso em fila grande).")

    return resultados


def main():
    triagem = TriagemBayesiana()

    fila_pequena = gerar_fila_pacientes(7, triagem, seed=1)
    rodar_experimento(fila_pequena, risco_linear, rotulo="Pequeno - risco linear")
    rodar_experimento(fila_pequena, risco_exponencial, rotulo="Pequeno - risco exponencial")

    fila_media = gerar_fila_pacientes(25, triagem, seed=2)
    rodar_experimento(fila_media, risco_linear, rotulo="Médio - risco linear")
    rodar_experimento(fila_media, risco_exponencial, rotulo="Médio - risco exponencial")


if __name__ == "__main__":
    main()
