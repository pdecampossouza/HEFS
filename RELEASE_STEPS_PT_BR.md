# Primeira publicação da HEFS 0.1.0a3

Este roteiro não cria repositório, release, publicação PyPI ou DOI automaticamente. Execute somente no diretório separado `HEFS_Release_0.1.0a3`, gerado mediante sua confirmação explícita de GPL-3.0-only e permissões. Os resultados históricos permanecem inalterados. Não publique a árvore de QA, a pasta de revisão ou a wheel anterior.

## 1. Validação antes de enviar qualquer arquivo

No PowerShell aberto na árvore preparada:

```powershell
if (-not (Select-String -Quiet -SimpleMatch 'Publication approved: yes' LICENSE_STATUS.md)) { throw 'Aprovacao pendente' }
if (Test-Path QA_ONLY_DO_NOT_UPLOAD.txt) { throw 'QA only' }
$repo = (Get-Location).Path
$buildEnv = Join-Path $env:TEMP ("hefs-release-" + (Get-Date -Format yyyyMMddHHmmss))
py -3.12 -m venv $buildEnv
$py = Join-Path $buildEnv 'Scripts\python.exe'
& $py -m pip install --upgrade pip build twine
if ($LASTEXITCODE -ne 0) { throw 'Instalacao falhou' }
$dist = Join-Path $buildEnv 'dist'
& $py -m build --outdir $dist
if ($LASTEXITCODE -ne 0) { throw 'Build falhou' }
& $py -m twine check "$dist\*"
if ($LASTEXITCODE -ne 0) { throw 'Twine falhou' }
& $py tools/check_release.py $dist --report "$buildEnv\release_hashes.json"
if ($LASTEXITCODE -ne 0) { throw 'Metadados invalidos' }
$wheel = Get-ChildItem "$dist\*.whl" | Select-Object -First 1
$env:PYTHONPATH = ''
& $py -m pip install --no-cache-dir "$($wheel.FullName)[validation,iefs]"
if ($LASTEXITCODE -ne 0) { throw 'Instalacao da wheel falhou' }
& $py -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Dependencias incompativeis' }
Push-Location $buildEnv
try {
 & $py -c "import hefs,iefs; assert hefs.__version__=='0.1.0a3' and iefs.__version__=='0.3.0a2'; print(hefs.__file__); print(iefs.__file__)"
 if ($LASTEXITCODE -ne 0) { throw 'Versao incorreta' }
 & $py -m unittest discover -s "$repo\tests" -v
 if ($LASTEXITCODE -ne 0) { throw 'Testes falharam' }
} finally { Pop-Location }
& $py -m pip install -r requirements-docs.txt
& $py tools/build_docs.py
if ($LASTEXITCODE -ne 0) { throw 'Site falhou' }
& $py tools/check_docs.py
if ($LASTEXITCODE -ne 0) { throw 'Links quebrados' }
```

Confira os 67 testes sem falhas, erros ou skips inesperados e abra `OPEN_HEFS_DOCS.bat`. A3 e o novo painel ainda precisam de verificação visual independente. A versão da IEFS deve vir do PyPI neste teste. Registre `pip freeze` e preserve `release_hashes.json`. Use Python 3.12 no Windows. Se qualquer passo falhar, não publique.

## 2. GitHub (somente após revisão)

Crie um repositório vazio `HEFS` em https://github.com/new, preferencialmente privado para a revisão inicial, sem README ou LICENSE gerados pelo GitHub. Confirme se o nome está disponível. O nome sugerido do PyPI não é garantia de registro: confira https://docs.pypi.org/project-management/choosing-a-name/.

```powershell
Set-Location $repo
git init -b main
git add .
git diff --cached --stat
git status
```

Revise a lista: não inclua `.venv`, `site`, `dist`, relatórios pessoais, credenciais, PDFs de artigos ou dados privados. Somente depois:

```powershell
git commit -m "Initial HEFS research alpha 0.1.0a3"
git remote add origin https://github.com/pdecampossouza/HEFS.git
git push -u origin main
```

Se já existir um repositório Git, use o clone e sincronize em vez de `git init`. Confira acesso/visibilidade antes de qualquer upload. Quando a revisão estiver concluída, torne-o público para GitHub Pages e Zenodo. Não publique o site se os recursos ainda não puderem ser redistribuídos.

## 3. PyPI

Use apenas as duas distribuições que passaram acima. A pasta `$dist` fica fora do repositório. Não envie a wheel de teste da versão anterior. Use a conta PyPI e token oficial (não coloque o token no código ou no chat).

```powershell
& $py -m twine check "$dist\*"
if ($LASTEXITCODE -ne 0) { throw 'Twine falhou' }
& $py -m twine upload "$dist\*"
if ($LASTEXITCODE -ne 0) { throw 'Upload falhou' }
```

Confirme a página `https://pypi.org/project/human-guided-evolving-fuzzy-systems/0.1.0a3/` e compare os SHA-256 oficiais com seu relatório. Teste uma instalação nova: `python -m pip install human-guided-evolving-fuzzy-systems==0.1.0a3`. Em uma nova venv, instale os extras `[validation,iefs]` e reexecute os testes. Não reutilize uma versão depois de publicada.

## 4. GitHub Pages e DOI

Em Settings > Pages, Source = GitHub Actions. Em Actions > HEFS documentation, primeiro execute com `publish=false` para preview; depois, com `publish=true`, após aprovação e confirmação de visibilidade. O endereço esperado é https://pdecampossouza.github.io/HEFS/. Confira a URL real da execução.

Conecte o repositório público ao Zenodo antes de criar a release: https://zenodo.org/account/settings/github/. Depois:

```powershell
Set-Location $repo
git tag -a v0.1.0a3 -m "HEFS first research alpha release"
git push origin v0.1.0a3
```

Crie uma release em https://github.com/pdecampossouza/HEFS/releases/new selecionando a tag e marcando pre-release. Título: `HEFS v0.1.0a3 — Human-guided Evolving Fuzzy Systems`. Use o resumo da versão no CHANGELOG.md, sem alegar superioridade ou ensaios reais com humanos. Verifique se Zenodo arquivou a release e atribuiu um DOI; se a pre-release não for capturada automaticamente, use o depósito manual, vinculado à versão exata. Não reutilize o DOI da IEFS. Registre os DOIs de versão e conceito corretamente. Atualize os links de citação no GitHub após a atribuição; eventual mudança de metadados da wheel requer nova versão.

Referências oficiais: https://packaging.python.org/en/latest/tutorials/packaging-projects/ ; https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages ; https://docs.github.com/en/repositories/archiving-a-github-repository/referencing-and-citing-content .
