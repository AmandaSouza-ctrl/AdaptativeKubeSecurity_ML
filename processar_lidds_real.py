import os
import zipfile
import pandas as pd

# Defina os caminhos locais da sua máquina
pasta_lidds_raiz = r"C:\Users\Elisa de Jesus\Downloads\Amanda\Bruteforce_CWE-307\Bruteforce_CWE-307"
caminho_saida_csv = r"C:\Users\Elisa de Jesus\Downloads\Amanda\lid_ds_sequences.csv"

todos_os_dados = []

# Mapeamento automático de labels baseado na pasta onde o arquivo está
# 'training', 'validation' e 'test' contêm misturas de dados normais e ataques
# O dataset costuma trazer a label no nome do arquivo ou dentro dele.
# Para garantir o funcionamento inicial, coletaremos as sequências estruturadas:

print("🚀 Iniciando a extração em massa dos contêineres do LID-DS...")

subpastas = ['training', 'validation', 'test']

for sub in subpastas:
    caminho_sub = os.path.join(pasta_lidds_raiz, sub)
    if not os.path.exists(caminho_sub):
        continue
        
    print(f"\n📁 Processando a pasta: {sub}")
    arquivos_pasta = os.listdir(caminho_sub)
    
    # Filtra apenas os arquivos compactados (.zip)
    arquivos_zip = [f for f in arquivos_pasta if f.endswith('.zip')]
    
    # Vamos processar até 30 contêineres para não estourar a memória logo de início
    for arq in arquivos_zip[:30]:
        caminho_zip = os.path.join(caminho_sub, arq)
        nome_conteiner = arq.replace('.zip', '')
        
        try:
            with zipfile.ZipFile(caminho_zip, 'r') as z:
                # Lista os arquivos de texto dentro do zip do contêiner
                for num_arquivo in z.namelist():
                    # Ignora metadados ou pastas internas do zip
                    if num_arquivo.endswith('/') or '__MACOSX' in num_arquivo:
                        continue
                        
                    with z.open(num_arquivo) as f:
                        linhas = f.read().decode('utf-8', errors='ignore').splitlines()
                        
                        # No LID-DS, se o arquivo contiver o ataque, ele costuma ser identificado no nome
                        # Vamos assumir uma regra básica do dataset: arquivos normais vs exploit
                        label = 1 if 'attack' in num_arquivo.lower() or 'exploit' in num_arquivo.lower() else 0
                        
                        for linha in lines:
                            syscall = linha.strip()
                            if syscall:
                                todos_os_dados.append({
                                    "syscall_name": syscall,
                                    "label": label,
                                    "conteiner": nome_conteiner,
                                    "origem": sub
                                })
        except Exception as e:
            print(f"❌ Erro ao abrir o contêiner {arq}: {e}")

# Salva tudo no formato consolidado
if todos_os_dados:
    df_final = pd.DataFrame(todos_os_dados)
    print("\n📊 Processamento Concluído!")
    print(f"Total de linhas de syscalls extraídas: {len(df_final)}")
    print("\nDistribuição preliminar por Classe (0=Normal, 1=Ataque):")
    print(df_final['label'].value_counts())
    
    df_final.to_csv(caminho_saida_csv, index=False)
    print(f"\n🎉 Sucesso! Arquivo pronto em: {caminho_saida_csv}")
else:
    print("❌ Nenhum arquivo de log válido foi extraído de dentro dos arquivos zip.")