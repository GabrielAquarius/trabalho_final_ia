from __future__ import annotations

import heapq
import itertools
import math
from dataclasses import dataclass, field
from typing import Callable, Iterable


@dataclass(frozen=True)
class Paciente:
    id: str
    nome: str
    p_grave: float
    tempo_espera: float
    tempo_atendimento: float


def risco_linear(paciente: Paciente, tempo_espera_total: float) -> float:
    """risco(paciente) = P(gravidade_alta) x tempo_esperando  (seção 3.3)."""
    return paciente.p_grave * tempo_espera_total


def _risco_linear_derivada(paciente: Paciente, tempo_espera_total: float) -> float:
    """d(risco_linear)/d(tempo) - constante, pois a função é linear."""
    return paciente.p_grave


risco_linear.derivada = _risco_linear_derivada


def risco_exponencial(paciente: Paciente, tempo_espera_total: float, tau: float = 20.0) -> float:
    """risco(paciente) = P(gravidade_alta) x e^(tempo_esperando / tau)  (seção 3.3)."""
    return paciente.p_grave * math.exp(tempo_espera_total / tau)


def _risco_exponencial_derivada(paciente: Paciente, tempo_espera_total: float, tau: float = 20.0) -> float:
    """d(risco_exponencial)/d(tempo) = risco_exponencial(t) / tau (derivada exata)."""
    return risco_exponencial(paciente, tempo_espera_total, tau) / tau


risco_exponencial.derivada = _risco_exponencial_derivada


@dataclass(frozen=True)
class Estado:
    restantes: frozenset[str]
    tempo_global: float

    def eh_objetivo(self) -> bool:
        return len(self.restantes) == 0


@dataclass(order=True)
class NoAStar:
    f: float
    contador: int
    estado: Estado = field(compare=False)
    g: float = field(compare=False)
    caminho: tuple = field(compare=False)
    tempos_espera: dict = field(compare=False)


class AgendadorAStar:
    def __init__(self, pacientes: Iterable[Paciente], funcao_risco: Callable = risco_linear,
                 max_expansoes: int = 200_000):
        self.pacientes = {p.id: p for p in pacientes}
        self.funcao_risco = funcao_risco
        self.max_expansoes = max_expansoes

    def _derivada(self, paciente: Paciente, tempo: float) -> float:
        derivada_analitica = getattr(self.funcao_risco, "derivada", None)
        if derivada_analitica is not None:
            return derivada_analitica(paciente, tempo)

        eps = 1e-4
        if tempo <= eps:
            return 0.0
        r_atual = self.funcao_risco(paciente, tempo)
        r_antes = self.funcao_risco(paciente, tempo - eps)
        return max((r_atual - r_antes) / eps, 0.0)

    def _taxa_secante(self, paciente: Paciente, t0: float, t1: float) -> float:
        """Inclinação da secante do risco entre t0 e t1."""
        if t1 - t0 < 1e-9:
            return self._derivada(paciente, t0)
        return (self.funcao_risco(paciente, t1) - self.funcao_risco(paciente, t0)) / (t1 - t0)

    def _heuristica(self, restantes: frozenset[str], tempos_espera: dict) -> float:
        if not restantes:
            return 0.0

        horizonte = sum(self.pacientes[pid].tempo_atendimento for pid in restantes)
        taxas = {
            pid: self._taxa_secante(self.pacientes[pid], tempos_espera[pid], tempos_espera[pid] + horizonte)
            for pid in restantes
        }
        tempos_atendimento = {pid: self.pacientes[pid].tempo_atendimento for pid in restantes}

        ordem = sorted(restantes, key=lambda pid: tempos_atendimento[pid] / max(taxas[pid], 1e-9))

        risco_base = sum(self.funcao_risco(self.pacientes[pid], tempos_espera[pid]) for pid in restantes)

        incremento = 0.0
        tempo_acumulado = 0.0
        for pid in ordem:
            incremento += taxas[pid] * tempo_acumulado
            tempo_acumulado += tempos_atendimento[pid]

        return risco_base + incremento

    def buscar(self) -> dict:
        ids_iniciais = frozenset(self.pacientes.keys())
        tempos_iniciais = {p.id: p.tempo_espera for p in self.pacientes.values()}

        estado_inicial = Estado(ids_iniciais, 0.0)
        h0 = self._heuristica(ids_iniciais, tempos_iniciais)

        contador = itertools.count()
        fronteira = []
        heapq.heappush(fronteira, NoAStar(h0, next(contador), estado_inicial, 0.0, tuple(), tempos_iniciais))

        melhor_g = {}
        expansoes = 0

        while fronteira:
            no = heapq.heappop(fronteira)
            expansoes += 1

            chave_estado = no.estado.restantes
            if chave_estado in melhor_g and melhor_g[chave_estado] <= no.g:
                continue
            melhor_g[chave_estado] = no.g

            if no.estado.eh_objetivo():
                return {
                    "ordem": no.caminho,
                    "risco_acumulado_total": no.g,
                    "expansoes": expansoes,
                }

            if expansoes > self.max_expansoes:
                return self._completar_gulosamente(no)

            for pid_escolhido in no.estado.restantes:
                paciente = self.pacientes[pid_escolhido]
                tempo_atendimento = paciente.tempo_atendimento
                novo_tempo_global = no.estado.tempo_global + tempo_atendimento

                outros = no.estado.restantes - {pid_escolhido}
                novos_tempos_espera = dict(no.tempos_espera)
                custo_acao = 0.0
                for pid in outros:
                    espera_antes = novos_tempos_espera[pid]
                    espera_depois = espera_antes + tempo_atendimento
                    custo_acao += (self.funcao_risco(self.pacientes[pid], espera_depois) -
                                   self.funcao_risco(self.pacientes[pid], espera_antes))
                    novos_tempos_espera[pid] = espera_depois
                novos_tempos_espera.pop(pid_escolhido, None)

                novo_g = no.g + max(custo_acao, 0.0)

                if outros in melhor_g and melhor_g[outros] <= novo_g:
                    continue

                novo_estado = Estado(outros, novo_tempo_global)
                h = self._heuristica(outros, novos_tempos_espera)
                f = novo_g + h

                heapq.heappush(fronteira, NoAStar(
                    f, next(contador), novo_estado, novo_g,
                    no.caminho + (pid_escolhido,), novos_tempos_espera
                ))

        return {"ordem": tuple(), "risco_acumulado_total": float("inf"), "expansoes": expansoes}

    def _completar_gulosamente(self, no: NoAStar) -> dict:
        restantes = dict(no.tempos_espera)
        tempo_global = no.estado.tempo_global
        caminho = list(no.caminho)
        g = no.g

        while restantes:
            pid_escolhido = max(restantes, key=lambda pid: self.funcao_risco(self.pacientes[pid], restantes[pid]))
            tempo_atendimento = self.pacientes[pid_escolhido].tempo_atendimento
            tempo_global += tempo_atendimento
            del restantes[pid_escolhido]
            for pid in restantes:
                antes = restantes[pid]
                depois = antes + tempo_atendimento
                g += max(self.funcao_risco(self.pacientes[pid], depois) -
                         self.funcao_risco(self.pacientes[pid], antes), 0.0)
                restantes[pid] = depois
            caminho.append(pid_escolhido)

        return {"ordem": tuple(caminho), "risco_acumulado_total": g, "expansoes": self.max_expansoes}


def calcular_risco_total(ordem: tuple, pacientes: dict, funcao_risco: Callable) -> float:
    tempos_espera = {p.id: p.tempo_espera for p in pacientes.values()}
    tempo_global = 0.0
    restantes = set(pacientes.keys())
    total = 0.0

    for pid_escolhido in ordem:
        tempo_atendimento = pacientes[pid_escolhido].tempo_atendimento
        restantes.discard(pid_escolhido)
        for pid in restantes:
            antes = tempos_espera[pid]
            depois = antes + tempo_atendimento
            total += max(funcao_risco(pacientes[pid], depois) - funcao_risco(pacientes[pid], antes), 0.0)
            tempos_espera[pid] = depois
        tempo_global += tempo_atendimento

    return total


def ordem_fifo(pacientes: dict) -> tuple:
    return tuple(p.id for p in sorted(pacientes.values(), key=lambda p: -p.tempo_espera))


def ordem_gulosa(pacientes: dict) -> tuple:
    return tuple(p.id for p in sorted(pacientes.values(), key=lambda p: -p.p_grave))