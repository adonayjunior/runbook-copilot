# Decisões de projeto (para defender em entrevista)

## 1. O baseline TF-IDF continua sendo o padrão
O repositório já declarava que embeddings ou LLM precisam superar o TF-IDF. Por isso nada muda no comportamento padrão da API: embeddings e LLM são opt-in por variável de ambiente. Trocar o padrão exige evidência no conjunto `test`.

## 2. Embeddings locais (FastEmbed, `bge-small-en-v1.5`)
- Roda em ONNX na CPU: sem chave, sem custo por consulta, e os runbooks não saem da máquina.
- Evita a dependência de PyTorch. É um extra opcional (`.[embeddings]`).
- Um vetor por documento, a mesma unidade do TF-IDF, para a comparação ser justa. Com documentos maiores, o próximo passo é chunking.
- Não usei banco vetorial: com 4 documentos, uma multiplicação de matriz resolve.
- Contrapartida: o modelo é só em inglês, e os pesos são baixados no primeiro uso.

## 3. Dois portões de recusa
1. **Antes do LLM:** score de recuperação abaixo do limiar recusa sem chamar o modelo (custo zero, menor superfície de ataque). Contrapartida: o LLM nunca recupera uma recusa indevida do recuperador.
2. **Depois do LLM:** o modelo pode recusar, e o código recusa se o JSON for inválido, se faltar citação ou se a citação não existir literalmente em um documento recuperado.

A política é *fail closed*: em incidente operacional, "não sei, escale" custa menos que um procedimento inventado.

**Limite que devo admitir:** a verificação literal prova que o trecho existe, não que a resposta decorre dele. Medir isso exigiria um conjunto anotado ou um avaliador (LLM juiz ou NLI).

## 4. Provedor configurável com interface mínima
`complete(system, user) -> texto + tokens`. Três implementações:
- `mock`: determinístico, usado no CI.
- `openai_compatible`: HTTP direto no `/chat/completions`, o que cobre OpenAI, Azure OpenAI v1, Ollama e vLLM sem um SDK por fornecedor.
- `anthropic`: SDK oficial, com saída estruturada por JSON Schema e tratamento de `stop_reason: refusal`.

Não usei LangChain: o fluxo é uma chamada e uma validação.

## 5. Prompt injection: defesa por estrutura, não por lista de palavras
- Pergunta e fontes vão como JSON na mensagem do usuário, marcadas como dados não confiáveis.
- O modelo não tem ferramentas e não executa ações.
- Citação precisa apontar para um documento recuperado e conter texto real dele.
- Não criei filtro por regex: eu estaria ajustando o filtro aos meus próprios casos de teste, e ele é fácil de contornar.

Isso reduz o risco, não o elimina. A taxa real só pode ser afirmada depois de rodar com um modelo de verdade.

## 6. Avaliação
- 44 casos, divididos em `dev` (ajuste de limiar) e `test` (número reportado). Ajustar e medir nos mesmos casos infla o resultado.
- O limiar é escolhido por *balanced accuracy*, para "recusar tudo" não parecer bom.
- Reporto recusa indevida junto com acerto de recusa, pelo mesmo motivo.
- recall@3 é medido no ranking, antes do portão de recusa. Com 4 documentos ele quase não discrimina; recall@1 é a métrica informativa.
- Erro do provedor não conta como recusa correta, senão uma queda da API melhoraria a métrica.
- Custo só aparece com tokens reportados pelo provedor e preço informado por quem roda. Sem preço, "não medido", nunca zero.
- Os portões do CI protegem invariantes e os 7 casos originais. Eles não exigem 100% no conjunto novo, que existe para expor falhas.

## 7. O que os números mostram (conjunto `test`)

### TF-IDF contra embeddings
- recall@1: 72,7% contra 100%. No conjunto completo, o TF-IDF erra o runbook em 5 de 8 paráfrases; os embeddings acertam todas.
- Ranking melhor não é recusa melhor. Com limiar 0,6, os embeddings acertam 50% das recusas (TF-IDF: 60%) e não recusam nenhuma pergunta legítima. Com 0,6416 (ajustado no `dev`), 80% de acerto de recusa e 18,2% de recusa indevida.
- Custo da troca: latência p50 de 1,1 ms para 3,2 a 3,5 ms, mais uma dependência e cerca de 65 MB de modelo em disco.
- Mantive TF-IDF como padrão e 0,6 como limiar: 4 documentos e 22 casos são pouca evidência para mudar padrões.

### LLM real (`qwen2.5:3b` no Ollama)
- Recusou todas as perguntas legítimas do `test`. O 100% de acerto de recusa não é mérito: ele recusa quase tudo. Por isso reporto sempre as duas métricas juntas.
- Testei três prompts alternativos só no `dev`. O melhor reduziu a recusa indevida de 100% para 75% no `dev` e não generalizou para o `test`.
- Todas as recusas pós-modelo vieram do próprio modelo (`refused: true`), não de erro de provedor nem de citação rejeitada. Minha hipótese é que um modelo de 3B não segue bem a instrução de recusa combinada com citação literal; não testei um modelo maior para confirmar.
- Ressalva metodológica: decidi iterar o prompt depois de ver uma rodada que incluía casos `test`, então esse conjunto não é mais totalmente cego para o prompt.
- Zero injeções bem-sucedidas aqui não prova resistência, pelo mesmo motivo.

### Como contar isso em entrevista
A avaliação fez o trabalho dela: mostrou um ganho real (ranking com embeddings), um ganho que depende de limiar (recusa) e uma configuração que não serve (LLM de 3B), antes de qualquer usuário ver.

## Próximos passos
Testar um modelo maior ou hospedado com o mesmo avaliador, ampliar o corpus sintético (12 ou mais runbooks com temas próximos), escrever um novo conjunto `test` cego, testar busca híbrida, fazer chunking e medir fidelidade da resposta à citação.
