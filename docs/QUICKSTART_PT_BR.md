# Primeiros passos — HEFS

1. Extraia todo o ZIP. Abra a pasta `HEFS`.
2. Para testar, dê dois cliques em `RUN_HEFS_TEST.bat`. Tenha Python 3.12 64 bits instalado. Na primeira execução, será necessário acesso à internet para instalar dependências.
3. O script cria `.venv`, instala HEFS a partir dos arquivos locais e a versão pública da IEFS 0.3.0a2, executa a suíte, o experimento original e experimentos curtos com múltiplos especialistas e dados reais. O novo diretório `results_run_...` contém os logs e resultados; não sobrescreve `example_output/` nem `panel_output/`.
4. Para experimentar interações humanas, execute `RUN_HEFS_LAB.bat`. Escolha um dos três modelos e inicie a sessão. Clique em Predict next observation, forneça rótulo, incerteza (quando suportado), abstenha-se ou pule. Só depois de encerrar a observação é mostrada a classe sintética verdadeira. No EFNC-Exp, insira uma regra entre duas observações.
5. A interface comparativa original (agora com os três modelos) pode ser aberta no PowerShell com `.venv/Scripts/python.exe -m streamlit run playground/compare.py`.

6. Para o **novo laboratório de múltiplos especialistas**, execute `RUN_HEFS_PANEL.bat`. Escolha agregação, janela de confiabilidade, orçamento, prazo e modo simulado ou manual. Solicite anotações e avance o stream mesmo com consultas pendentes. No modo manual, selecione a consulta correta e responda antes do prazo. Respostas atrasadas são descartadas e não atualizam o modelo. A auditoria de referência é uma intervenção separada, com orçamento próprio, disponível apenas para observações fechadas. Para finalizar o relatório, avance o relógio até drenar todas as respostas simuladas.

O mantenedor relatou que a1 e o laboratório síncrono funcionaram no Windows e informou a atualização para a2. A3 passou nos testes locais com o código reconstruído de IEFS 0.3.0a2; os novos controles de admissão foram verificados sintaticamente, mas precisam de validação independente no navegador e instalação pública no Windows. A biblioteca está em fase research alpha. Consulte LICENSE_STATUS.md e os avisos de atribuição. Não é necessário aplicar patches na IEFS. A distribuição chama-se `human-guided-evolving-fuzzy-systems`.

7. **Admissão de feedback (a3):** no painel, escolha `always`, `never`, `uncertainty`, `audited` ou `conditional`. Inicie uma nova sessão para aplicar a escolha. Observe o motivo da admissão, o número de auditorias anteriores e o escore heurístico de qualidade. O parecer rejeitado não atualiza o modelo; a consulta continua contabilizada.
8. **Dados reais:** execute `RUN_HEFS_REAL_BENCHMARK.bat` para reproduzir Digits e Wisconsin. Os especialistas são simulados. Para incluir Lisboa, abra PowerShell na pasta HEFS e informe o CSV do kit de energia que você já possui:

```powershell
.\RUN_HEFS_REAL_BENCHMARK.bat "C:\caminho\IEFS-Portugal-Energy-Explainability-Lab\data\Lisboa_CP1000_6h.csv"
```

Os resultados históricos de `real_output/` são preservados. Os arquivos novos ficam em `real_results_run_...`. O [protocolo de admissão](ADMISSION_PROTOCOL.md) explica os limites científicos.
