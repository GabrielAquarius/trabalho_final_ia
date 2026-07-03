# Sistema Inteligente de Triagem em Pronto-Socorro

Trabalho final da disciplina de Inteligência Artificial Aplicada. O sistema
combina dois módulos para decidir a ordem de atendimento de pacientes em um
pronto-socorro:

1. **Rede Bayesiana** — estima a probabilidade de gravidade de cada paciente
   a partir de sintomas e sinais vitais.
2. **Algoritmo A*** — usa essa probabilidade, combinada ao tempo de espera,
   para encontrar a ordem de atendimento que minimiza o risco acumulado de
   deterioração da fila.

Os dois módulos se comunicam: a saída da rede bayesiana (P(gravidade alta))
alimenta diretamente a função de custo do A*.

## Estrutura do repositório

```
triagem_ia/
├── bayesian/
│   └── bayesian_network.py    # Módulo 1: rede bayesiana (pgmpy)
├── search/
│   └── astar_scheduler.py     # Módulo 2: busca A*, FIFO e Gulosa
├── simulation/
│   └── simulation.py          # Integração dos módulos + experimentos
└── requirements.txt
```

### Módulo 1 — `bayesian_network.py`

Define a rede com as variáveis Febre, Saturação de O₂, Pressão Arterial,
Frequência Cardíaca, Nível de Dor e Idade/Doença Crônica, todas apontando
para o nó central **Gravidade** (baixa / média / alta). As CPTs foram
estimadas com base em princípios gerais do Protocolo de Manchester; como o
grupo não teve acesso a uma base de dados real, os valores são estimativas
plausíveis, conforme documentado nos comentários do próprio arquivo.

Expõe a classe `TriagemBayesiana`, cujo método `inferir_gravidade(evidencias)`
aceita um dicionário parcial de sintomas (dados faltantes são tratados
naturalmente pela inferência) e retorna a distribuição de probabilidade sobre
`{"baixa", "media", "alta"}`.

### Módulo 2 — `astar_scheduler.py`

Implementa a busca A* sobre o espaço de ordens possíveis de atendimento:

- **Estado**: conjunto de pacientes restantes + tempo global decorrido.
- **Ação**: escolher o próximo paciente a atender.
- **Custo**: risco acumulado por todos os pacientes que continuam esperando
  durante o atendimento do paciente escolhido.
- **Heurística**: soma dos riscos atuais dos pacientes restantes (admissível).

Inclui duas funções de risco (`risco_linear` e `risco_exponencial`, seção
3.3 do enunciado) e as estratégias de comparação `ordem_fifo` e
`ordem_gulosa`. Para filas grandes (ex. 20-30 pacientes), onde o espaço de
permutações é fatorial, há uma salvaguarda que completa a solução de forma
gulosa após um número máximo de expansões, evitando explosão combinatória.

### Integração — `simulation.py`

Gera uma fila de pacientes simulados, passa cada um pela rede bayesiana,
alimenta o A* com os riscos resultantes e compara as três estratégias
(FIFO, Gulosa, A*) em dois cenários: pequeno (5-8 pacientes) e médio
(20-30 pacientes), imprimindo o risco acumulado total de cada uma.

## Instruções de Execução

### 1. Pré-requisitos

- Python 3.10+

### 2. Instalação das dependências

```bash
pip install -r requirements.txt
```

### 3. Executar o Módulo 1 isoladamente (exemplo de inferência)

```bash
python3 bayesian_network.py
```

Saída esperada: a distribuição de probabilidade P(Gravidade) para o paciente
de exemplo da seção 2.4 do enunciado.

### 4. Executar a simulação completa (integração + experimentos)

A partir da raiz do projeto:

```bash
python3 simulation.py
```

Isso executa, em sequência:

- Cenário pequeno (7 pacientes) com risco linear e exponencial;
- Cenário médio (25 pacientes) com risco linear e exponencial;

imprimindo, para cada cenário, o risco acumulado total de FIFO, Gulosa e A*,
e indicando a estratégia vencedora.

## Observações

- Os pacientes são gerados aleatoriamente (com seed fixa, para
  reprodutibilidade) por não haver uma base de dados real disponível, prática
  explicitamente permitida pelo enunciado (seção 9).
- No cenário médio, o A* pode recorrer à salvaguarda gulosa descrita acima
  devido ao tamanho do espaço de busca, o que é discutido no relatório
  técnico como uma limitação conhecida da abordagem.
