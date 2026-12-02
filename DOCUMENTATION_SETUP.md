# HEFS documentation: preview, build and deployment

**Versão documentada: 0.1.0a3.** Esta atualização acrescenta a documentação, sem alterar os modelos, os protocolos, os resultados experimentais ou a wheel anterior. Consulte LICENSE_STATUS.md para confirmar a aprovação registrada; o workflow exige a licença e o marcador de aprovação.

## 1. Visualização imediata (sem instalação)

Extraia todo o ZIP. Abra `HEFS/site/index.html` no navegador ou execute `OPEN_HEFS_DOCS.bat`. A navegação, as imagens, a busca e os exemplos funcionam localmente, sem CDN ou servidor. Links para artigos e repositórios externos precisam de internet.

## 2. Reconstruir a documentação

Na raiz do projeto, em PowerShell:

```powershell
py -3.12 -m venv .venv-docs
.venv-docs/Scripts/python.exe -m pip install -r requirements-docs.txt
.venv-docs/Scripts/python.exe tools/build_docs.py
.venv-docs/Scripts/python.exe tools/check_docs.py
```

Ou execute `BUILD_HEFS_DOCS.bat`. O ambiente da documentação é separado do ambiente científico. A pasta `site/` é gerada e ignorada pelo Git. O gerador usa Markdown-It e Pygments; não depende de IEFS, NumPy ou Streamlit. Ele não modifica arquivos de resultados. Para publicar uma nova versão, atualize as páginas de status e a referencia de API conforme a nova versão; não renomeie resultados anteriores.

## 3. Estrutura

- `site_docs/`: páginas introdutórias, tutoriais, identidade visual e scripts estáticos.
- `docs/`: notas matemáticas, contratos, validação e extensão (fonte original preservada).
- `examples/`: scripts executáveis usados nos tutoriais.
- `example_output/`, `panel_output/`, `real_output/`: figuras e resultados arquivados.
- `tools/build_docs.py`, `tools/check_docs.py`: geração e verificação offline.
- `.github/workflows/hefs-pages.yml`: workflow manual de build/deploy.
- `site/`: HTML estático gerado; não é necessário enviar ao GitHub.

## 4. Publicação no GitHub Pages (depois da aprovação)

1. Confirme autoria, permissões de redistribuição, licenças dos componentes e termos dos dados. Revise os artefatos experimentais e exclua qualquer dado pessoal. Escolha um nome de repositório disponível e uma licença compatível. O nome HEFS e a distribuição ainda são provisórios.
2. Somente depois de concluir essa revisão, adicione o arquivo `LICENSE` com a licença aprovada, atualize `LICENSE_STATUS.md` e acrescente a linha exata `Publication approved: yes`. Atualize também o status nos documentos, os metadados do pacote e as referências, para não divulgar informações antigas. O marcador é uma trava de processo, não uma verificação jurídica automática.
3. Crie o repositório HEFS no GitHub, envie o código e os fontes do site, sem a pasta `site/`, `.venv/`, `.venv-docs/`, `dist/` ou resultados novos de teste. Para a primeira publicação, revise `git status` e `git diff --cached --stat` antes de enviar. Se já tiver um repositório, use o clone existente. Não execute `git init` sobre um clone.
4. Em Settings > Pages, selecione **GitHub Actions** como source. Em Actions > HEFS documentation, selecione **Run workflow**. O padrão `publish=false` produz um artefato de preview sem deploy. O modo `publish=true` exige a aprovação registrada e dispara o deploy. O workflow não executa automaticamente em push. Configure proteção de branch/ambiente se necessário.
5. Após deploy bem-sucedido, o GitHub Actions mostra o URL real do site. Se o repositório tiver o nome `HEFS` sob `pdecampossouza`, o endereço esperado é `https://pdecampossouza.github.io/HEFS/` (não está ativo nem verificado por este pacote). Revise a visibilidade: GitHub Pages pode ser público mesmo com repositório privado. O workflow não substitui essa verificação. O gerador inclui `noindex` na fase de revisão; remova esse metadado no template apenas quando a publicação e a indexação forem desejadas.

A publicação PyPI/Zenodo é uma etapa separada. Não reutilize um número de versão publicado para enviar uma wheel modificada. Nenhum upload remoto foi realizado nesta atualização.

Referência oficial: [GitHub Pages custom workflows](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages).
