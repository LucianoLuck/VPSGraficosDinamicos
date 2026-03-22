from flask import Flask, request, Response
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import io

# Caminho do CSV
CSV_PATH = 'razao.csv'

# Carregar o CSV ao iniciar o app
df = pd.read_csv(CSV_PATH, parse_dates=['DataLancamento'])

# Garantir que as colunas existem
required_cols = {'Codigo','TituloConta','DataLancamento','CodigoEvento','Valor'}
if not required_cols.issubset(set(df.columns)):
    raise SystemExit("O CSV não possui as colunas esperadas: " + ", ".join(required_cols))

# Preparação de dados
df['Ano'] = df['DataLancamento'].dt.year
df['Mes'] = df['DataLancamento'].dt.month
df['Codigo'] = df['Codigo'].astype(str)
df['CodigoEvento'] = df['CodigoEvento'].astype(str)

# Anos disponíveis
anos_disponiveis = sorted(df['Ano'].dropna().unique())

# Codigos solicitados
CODIGOS = [301010000, 301040100, 302031300, 302061300,
            401010000, 401020000, 401030000, 401990101,
            401990102, 402000000]

# Função para calcular dados (mantida original)
def calcular_dados(ano):
    ano_i = int(ano)
    df_year = df[df['DataLancamento'].dt.year == ano_i].copy()

    codigos_receitas = ['401010000', '401990101', '401990102', '301010000']
    df_receitas = df_year[
        (df_year['Codigo'].isin(codigos_receitas)) &
        (df_year['CodigoEvento'].str.len() >= 4) &
        (df_year['CodigoEvento'].str[3] != '7')
    ]

    df_despesas = df_year[
        (df_year['Codigo'].str.startswith('3')) &
        (~df_year['Codigo'].isin(['302040100', '301010000', '302061300'])) &
        (df_year['CodigoEvento'].str.len() >= 4) &
        (df_year['CodigoEvento'].str[3] != '7')
    ]

    sums_receitas = df_receitas.groupby(df_receitas['DataLancamento'].dt.month)['Valor'].sum()
    sums_despesas = df_despesas.groupby(df_despesas['DataLancamento'].dt.month)['Valor'].sum()

    months = list(range(1, 13))
    receita_vals = sums_receitas.reindex(months, fill_value=0)
    despesas_vals = sums_despesas.reindex(months, fill_value=0)

    total_receitas = float(receita_vals.sum())
    total_despesas = float(despesas_vals.sum())

    return receita_vals, despesas_vals, total_receitas, total_despesas

# Helper para obter ano atual e possível anterior
def get_years_pair(year_str):
    try:
        year = int(year_str)
    except (TypeError, ValueError):
        return None, None, False
    prev = year - 1
    has_prev = prev in anos_disponiveis
    return year, (prev if has_prev else None), has_prev

# Pivot table helper: monta pivot com ano atual e anterior (quando houver)
def build_pivot_table_for_years(year_str):
    year_i, prev_year, has_prev = get_years_pair(year_str)

    if year_i is None:
        return None

    # Filtrar dados para os anos desejados (atuais e, se existir, anterior)
    years_to_include = [year_i]
    if has_prev:
        years_to_include.append(prev_year)

    df_sub = df[
        (df['Codigo'].astype(str).isin(list(map(str, CODIGOS)))) &
        (df['CodigoEvento'].str.len() >= 4) &
        (df['CodigoEvento'].str[3] != '7') &
        (df['DataLancamento'].dt.year.isin(years_to_include))
    ].copy()

    if df_sub.empty:
        return None

    df_sub['yr'] = df_sub['DataLancamento'].dt.year
    # Pivot: rows = TituloConta, cols = yr, values = soma de Valor
    pivot = pd.pivot_table(df_sub, values='Valor', index='TituloConta', columns='yr', aggfunc='sum')
    pivot = pivot.sort_index(axis=0)  # ordenar as linhas por TituloConta
    return pivot

# Render pivot HTML personalizado (alinha TituloConta à esquerda, cabeçalhos em negrito, valores à direita)
def render_pivot_html(pivot_df):
    if pivot_df is None or pivot_df.empty:
        return '<p>Nenhum dado disponível para o(s) ano(s) informado(s).</p>'

    # Garantir que as colunas são ordenadas por ano
    years = list(pivot_df.columns)
    # Cabeçalho
    html = '<table class="pivot-table" style="border-collapse: collapse; margin: 0 auto; font-family: Arial;">'
    html += '<thead><tr><th style="text-align:left; padding:6px 8px;">TituloConta</th>'
    for y in years:
        html += f'<th style="text-align:right; padding:6px 8px;">{int(y)}</th>'
    html += '</tr></thead><tbody>'

    # Linhas
    for idx, row in pivot_df.iterrows():
        html += f'<tr><td style="text-align:left; padding:6px 8px; font-weight: normal;">{idx}</td>'
        for y in years:
            val = row[y] if y in row else 0.0
            if pd.isna(val):
                val = 0.0
            html += f'<td style="text-align:right; padding:6px 8px; font-weight: normal;">{float(val):.2f}</td>'
        html += '</tr>'
    html += '</tbody></table>'
    return html

# Gráfico 1: Gráfico de barras (Receitas/Despesas) com séries de ano anterior quando disponível
def gerar_grafico(ano):
    year_i, prev_year, has_prev = get_years_pair(ano)
    if year_i is None:
        return None

    # Dados para o ano atual
    receita_vals, despesas_vals, total_receitas, total_despesas = calcular_dados(year_i)
    total_geral = total_receitas + total_despesas

    # Dados para o ano anterior (se existir)
    if has_prev:
        receita_prev, despesas_prev, total_receitas_prev, total_despesas_prev = calcular_dados(prev_year)
        months = list(range(1, 13))
        curr_r = receita_vals.reindex(months, fill_value=0).values
        curr_d = despesas_vals.reindex(months, fill_value=0).values
        prev_r = receita_prev.reindex(months, fill_value=0).values
        prev_d = despesas_prev.reindex(months, fill_value=0).values
    else:
        months = list(range(1, 13))
        curr_r = receita_vals.reindex(months, fill_value=0).values
        curr_d = despesas_vals.reindex(months, fill_value=0).values
        prev_r = None
        prev_d = None

    plt.style.use('ggplot')
    plt.figure(figsize=(12, 6))

    indices = np.arange(12)
    w = 0.26  # largura de cada barra

    if has_prev:
        plt.bar(indices - 0.5*w, prev_r, width=w, label='Receitas (Ano Anterior)',
                color='#a6cee3', edgecolor='black')
        plt.bar(indices - 0.5*w, prev_d, width=w, label='Despesas (Ano Anterior)',
                color='#fb9a99', edgecolor='black')
        plt.bar(indices + 0.5*w, curr_r, width=w, label='Receitas (Ano Atual)',
                color='#4e79a7', edgecolor='black')
        plt.bar(indices + 0.5*w, curr_d, width=w, label='Despesas (Ano Atual)',
                color='#e15759', edgecolor='black')
        plt.legend()
    else:
        plt.bar(indices, curr_r, width=w, label='Receitas',
                color='#4e79a7', edgecolor='black')
        plt.bar(indices, curr_d, width=w, label='Despesas',
                color='#e15759', edgecolor='black')
        plt.legend()

    plt.xlabel('Mês', fontsize=14)
    plt.ylabel('Soma do Valor', fontsize=14)
    title_year = year_i
    plt.title(f'Soma do Valor por Mês - Ano {title_year}', fontsize=16, fontweight='bold')
    plt.xticks(indices, [f'{m:02d}' for m in range(1, 13)], fontsize=12)
    plt.yticks(fontsize=12)
    plt.grid(axis='y', linestyle='--', alpha=0.7)

    max_val = max(list(curr_r) + list(curr_d) + (list(prev_r) if has_prev else [0]))
    y_offset = max_val * 0.03 if max_val > 0 else 0.1

    for i, v in enumerate(curr_r):
        plt.text(indices[i] + w/2, v + y_offset, f'{v:.2f}', ha='center', va='bottom', fontsize=9)
    for i, v in enumerate(curr_d):
        plt.text(indices[i] + 1.0*w, v + y_offset, f'{v:.2f}', ha='center', va='bottom', fontsize=9)

    if has_prev:
        for i, v in enumerate(prev_r):
            plt.text(indices[i] - 0.5*w, v + y_offset, f'{v:.2f}', ha='center', va='bottom', fontsize=9)
        for i, v in enumerate(prev_d):
            plt.text(indices[i] - 0.0*w, v + y_offset, f'{v:.2f}', ha='center', va='bottom', fontsize=9)

    total_text = f"Total Ano Atual: {total_receitas:.2f} | Total Ano Anterior: {total_receitas_prev:.2f} | Total Geral: {total_geral:.2f}" if has_prev else \
                 f"Total Receitas: {total_receitas:.2f} | Total Despesas: {total_despesas:.2f} | Total Geral: {total_geral:.2f}"
    if not has_prev:
        total_text = f"Total Receitas: {total_receitas:.2f} | Total Despesas: {total_despesas:.2f} | Total Geral: {total_geral:.2f}"
    plt.text(0.98, 0.92, total_text, transform=plt.gca().transAxes,
             ha='right', va='top', fontsize=12, bbox=dict(facecolor='white', alpha=0.6, edgecolor='none'))

    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    plt.close()
    buf.seek(0)
    return buf

# Gráfico de pizza
def gerar_grafico_pizza(ano):
    def obter_ano_valido(ano):
        try:
            a = int(ano)
        except (TypeError, ValueError):
            a = anos_disponiveis[-1] if anos_disponiveis else None
        if a is None:
            return None
        if a not in anos_disponiveis:
            a = anos_disponiveis[-1]
        return a

    ano_i = obter_ano_valido(ano)
    if ano_i is None:
        return None

    # Verificar ano anterior
    prev_year = ano_i - 1
    has_prev = prev_year in anos_disponiveis

    def draw_pizza(ax, year, label):
        _, _, total_receitas, total_despesas = calcular_dados(year)
        sizes = [abs(float(total_receitas)), abs(float(total_despesas))]
        labels = ['Receitas', 'Despesas']
        colors = ['#4e79a7', '#e15759']
        if sum(sizes) == 0:
            sizes = [1, 1]
        ax.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=90, colors=colors)
        ax.set_title(label, fontsize=16, fontweight='bold')
        ax.axis('equal')

    if has_prev:
        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        draw_pizza(axes[0], ano_i, f'Ano {ano_i}')
        draw_pizza(axes[1], prev_year, f'Ano {prev_year}')
        plt.tight_layout()
    else:
        fig, axes_single = plt.subplots(figsize=(6, 6))
        draw_pizza(axes_single, ano_i, f'Ano {ano_i}')

    buf = io.BytesIO()
    plt.tight_layout()
    plt.savefig(buf, format='png')
    plt.close()
    buf.seek(0)
    return buf

# Novo gráfico: Gráfico de barras horizontal para códigos que começam com 3
def gerar_grafico_codigo(ano):
    try:
        ano_i = int(ano)
    except (TypeError, ValueError):
        ano_i = anos_disponiveis[-1] if anos_disponiveis else None
    if ano_i is None:
        return None

    df_year = df[df['DataLancamento'].dt.year == ano_i].copy()
    has_prev = (ano_i - 1) in anos_disponiveis

    df_codes = df_year[
        (df_year['Codigo'].astype(str).str.startswith('3')) &
        (~df_year['Codigo'].astype(str).isin(['301010000','302040100','302061300'])) &
        (df_year['CodigoEvento'].astype(str).str.len() >= 4) &
        (df_year['CodigoEvento'].astype(str).str[3] != '7')
    ].copy()

    if df_codes.empty:
        return None

    df_codes['abs_Valor'] = df_codes['Valor'].abs()

    if has_prev:
        df_prev_year = df[(df['DataLancamento'].dt.year == (ano_i - 1))].copy()
        df_prev_codes = df_prev_year[
            (df_prev_year['Codigo'].astype(str).str.startswith('3')) &
            (~df_prev_year['Codigo'].astype(str).isin(['301010000','302040100','302061300'])) &
            (df_prev_year['CodigoEvento'].astype(str).str.len() >= 4) &
            (df_prev_year['CodigoEvento'].astype(str).str[3] != '7')
        ].copy()
        df_prev_codes['abs_Valor'] = df_prev_codes['Valor'].abs()

        curr_agg = df_codes.groupby('TituloConta')['abs_Valor'].sum().sort_values(ascending=False)
        prev_agg = df_prev_codes.groupby('TituloConta')['abs_Valor'].sum()
        prev_agg = prev_agg.reindex(curr_agg.index, fill_value=0)  # alinhar aos títulos do year atual
        categories = list(curr_agg.index)
        values_curr = [curr_agg[c] for c in categories]
        values_prev = [prev_agg.get(c, 0) for c in categories]

        plt.figure(figsize=(12, max(6, len(categories) * 0.5)))
        y = np.arange(len(categories))
        bar_h = 0.4

        plt.barh(y + bar_h/2, values_prev, height=bar_h, color='#e15759', edgecolor='black', label='Ano Anterior')
        plt.barh(y - bar_h/2, values_curr, height=bar_h, color='#4e79a7', edgecolor='black', label='Ano Atual')

        plt.yticks(y, categories, fontsize=10)
        plt.xlabel('Soma do Valor Absoluto', fontsize=12)
        plt.ylabel('TituloConta', fontsize=12)
        plt.title(f'Contribuição por Título de Conta - Ano {ano_i} (com Ano Anterior)', fontsize=14, fontweight='bold')
        plt.legend()
        plt.grid(axis='x', linestyle='--', alpha=0.7)

        for i, v in enumerate(values_curr):
            plt.text(v, i, f'{v:.2f}', va='center', ha='left', fontsize=9)
        for i, v in enumerate(values_prev):
            plt.text(v, i, f'{v:.2f}', va='center', ha='left', fontsize=9, color='white')

        buf = io.BytesIO()
        plt.tight_layout()
        plt.savefig(buf, format='png')
        plt.close()
        buf.seek(0)
        return buf
    else:
        # Ano atual apenas
        df_codes['abs_Valor'] = df_codes['Valor'].abs()
        agg = df_codes.groupby('TituloConta')['abs_Valor'].sum().sort_values(ascending=False)
        categories = list(agg.index)
        values = list(agg.values)

        plt.figure(figsize=(12, max(6, len(categories) * 0.5)))
        y_pos = np.arange(len(categories))
        plt.barh(y_pos, values, color='#4e79a7', edgecolor='black')
        plt.yticks(y_pos, categories, fontsize=10)
        plt.xlabel('Soma do Valor Absoluto', fontsize=12)
        plt.ylabel('TituloConta', fontsize=12)
        plt.title(f'Contribuição por Título de Conta - Ano {ano_i}', fontsize=14, fontweight='bold')
        plt.grid(axis='x', linestyle='--', alpha=0.7)

        for i, v in enumerate(values):
            plt.text(v, i, f'{v:.2f}', va='center', ha='left', fontsize=9)

        buf = io.BytesIO()
        plt.tight_layout()
        plt.savefig(buf, format='png')
        plt.close()
        buf.seek(0)
        return buf

# App Flask
app = Flask(__name__)

@app.route("/")
def home():
    anos = anos_disponiveis
    ano_atual = request.args.get('ano', None)
    if ano_atual is None and anos:
        ano_atual = str(anos[-1])
    ano_param = ano_atual if ano_atual is not None else ''

    # Pivot: ano atual e anterior (quando disponível)
    pivot_table = build_pivot_table_for_years(ano_param)
    pivot_html = render_pivot_html(pivot_table)

    html = f"""
    <html>
    <body style="font-family: Arial; text-align: center;">
      <h2>Gráfico Dinâmico (Escolha o Ano)</h2>
      <form method="get" action="/">
        Ano:
        <select name="ano">
    """
    for a in anos:
        selected = ' selected' if str(a) == str(ano_atual) else ''
        html += f'<option value="{a}"{selected}>{a}</option>'
    html += f"""
        </select>
        <input type="submit" value="Gerar Gráficos">
      </form>
      <div style="text-align:center; margin-top: 10px;">
        {pivot_html}
      </div>
      <br>
      <div style="text-align:center;">
        <img src="/grafico.png?ano={ano_param}" alt="Gráfico de Barras" />
      </div>
      <div style="text-align:center; margin-top:20px;">
        <img src="/grafico_pizza.png?ano={ano_param}" alt="Gráfico de Pizza" />
      </div>
      <div style="text-align:center;">
        <img src="/grafico_codigo.png?ano={ano_param}" alt="Gráfico de Contribuição por Título" />
      </div>
    </body>
    </html>
    """
    return html

@app.route("/grafico.png")
def grafico_png():
    ano = request.args.get("ano", None)
    buf = gerar_grafico(ano)
    if buf is None:
        fig, ax = plt.subplots(figsize=(6,4))
        ax.text(0.5, 0.5, 'Sem dados disponíveis', ha='center', va='center')
        buf = io.BytesIO()
        plt.savefig(buf, format='png')
        plt.close(fig)
        buf.seek(0)
    return Response(buf.getvalue(), mimetype='image/png')

@app.route("/grafico_pizza.png")
def grafico_pizza_png():
    ano = request.args.get("ano", None)
    buf = gerar_grafico_pizza(ano)
    if buf is None:
        fig, ax = plt.subplots(figsize=(6,6))
        ax.text(0.5, 0.5, 'Sem dados disponíveis', ha='center', va='center')
        buf = io.BytesIO()
        plt.savefig(buf, format='png')
        plt.close(fig)
        buf.seek(0)
    return Response(buf.getvalue(), mimetype='image/png')

@app.route("/grafico_codigo.png")
def grafico_codigo_png():
    ano = request.args.get("ano", None)
    buf = gerar_grafico_codigo(ano)
    if buf is None:
        fig, ax = plt.subplots(figsize=(6,4))
        ax.text(0.5, 0.5, 'Sem dados disponíveis', ha='center', va='center')
        buf = io.BytesIO()
        plt.savefig(buf, format='png')
        plt.close(fig)
        buf.seek(0)
    return Response(buf.getvalue(), mimetype='image/png')

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8000)