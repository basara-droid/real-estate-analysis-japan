import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import japanize_matplotlib
import os

BASE_DIR = os.path.dirname(__file__)
DATA_DIR = os.path.join(BASE_DIR, "data")

# データの合体
def load_data(file_names, data_dir):
    data_list = []
    for file in file_names:
        file_path = os.path.join(data_dir, file)
        df_tmp = pd.read_csv(file_path, encoding='cp932')
        data_list.append(df_tmp)
    return pd.concat(data_list, ignore_index=True)

file_names = ['tokyo.csv', 'kanagawa.csv', 'chiba.csv', 'saitama.csv']

df = load_data(file_names, DATA_DIR)

# 必要な列だけを抽出
def clean_data(df):
    columns_to_keep = [
        '都道府県名',
        '市区町村名',
        '最寄駅：名称',
        '取引価格（総額）',
        '面積（㎡）',
        '建築年'
    ]

    df_selected = df[columns_to_keep].copy()
    df_clean = df_selected.dropna()

    df_clean['価格_万円'] = df_clean['取引価格（総額）'] / 10000

    return df_clean
df_clean = clean_data(df)

print("-" * 30)
print(f"全データの合体成功！ 合計：{len(df)}件")
print("-" * 30)

print("-" * 30)
print("クリーニング後のデータ（最初の5行）:")
print(df_clean.head())

# 都道府県ごとの平均価格を計算してみる
def calculate_average_price(df_clean):
    return (
        df_clean
        .groupby('都道府県名')['価格_万円']
        .mean()
        .sort_values(ascending=False)
    )
result = calculate_average_price(df_clean)

# ---結果の表示 ---
print("-" * 30)
print("【速報】一都三県の平均取引価格（万円）:")
# 通貨のようにカンマ区切りで見やすく表示する
print(result.map('{:,.0f}万円'.format))

# --- 都道府県別の平均価格（棒グラフ）を作成して保存 ---
def plot_average_price(avg_price):
    sns.set_theme(style="whitegrid", font="IPAexGothic")
    plt.figure(figsize=(10, 6))

    sns.barplot(
        x=avg_price.index,
        y=avg_price.values
    )

    plt.title('一都三県の平均取引価格比較')
    plt.xlabel('都道府県')
    plt.ylabel('平均価格（万円）')
    plt.grid(axis='y', linestyle='--', alpha=0.7)

    plt.savefig('average_price.png')
    plt.close()

# グラフの見た目を綺麗にする設定
sns.set(font="IPAexGothic")
plt.figure(figsize=(10, 6))

# --- グラフ2：面積と価格の関係（散布図） ---
def create_scatter_plot(df_clean):
    plt.figure(figsize=(10, 6))

    df_filtered = df_clean[df_clean['価格_万円'] < 50000].copy()

    df_filtered['面積（㎡）'] = pd.to_numeric(
        df_filtered['面積（㎡）'],
        errors='coerce'
    )
    df_filtered = df_filtered.dropna(subset=['面積（㎡）'])

    sns.scatterplot(
        data=df_filtered,
        x='面積（㎡）',
        y='価格_万円',
        hue='都道府県名',
        alpha=0.5
    )

    plt.xlim(0, 300)
    plt.title('面積と価格の相関（5億円以下の物件）')
    plt.xlabel('面積（㎡）')
    plt.ylabel('価格（万円）')

    plt.savefig('scatter_price.png')
    plt.close()

# ---築年数の計算と分析 ---
# 「建築年」から数字だけを抜き出して「築年数」を作る
# ※データに「戦前」などが含まれる場合があるため、エラーを無視して数値化
# 築年数ごとの平均価格をグラフ化（資産価値の下落を可視化）
def create_depreciation_plot(df_clean):
    df_filtered = df_clean[df_clean['価格_万円'] < 50000].copy()

    # 建築年から西暦を抽出
    df_filtered['建築西暦'] = pd.to_numeric(
        df_filtered['建築年'].str.extract(r'(19\d{2}|20\d{2})')[0],
        errors='coerce'
    )

    # 築年数を計算
    df_filtered['築年数'] = 2026 - df_filtered['建築西暦']
    df_filtered = df_filtered.dropna(subset=['築年数'])

    # 折れ線グラフ
    plt.figure(figsize=(12, 6))
    sns.lineplot(
        data=df_filtered,
        x='築年数',
        y='価格_万円',
        hue='都道府県名',
        estimator='median'
    )

    plt.title('築年数による価格推移（中央値）')
    plt.xlabel('築年数（年）')
    plt.ylabel('価格（万円）')
    plt.grid(True)

    plt.savefig('depreciation_analysis.png')
    plt.close()

# --- 4. 市区町村別「コスパ」ランキング（1㎡あたりの円換算） ---
# 1㎡あたりの単価を「円」に変換（1万円 = 10000円）
def calculate_cost_performance(df_clean):
    df_filtered = df_clean.copy()

    # 面積を数値化
    df_filtered['面積（㎡）'] = pd.to_numeric(
        df_filtered['面積（㎡）'],
        errors='coerce'
    )
    df_filtered = df_filtered.dropna(subset=['面積（㎡）'])

    # ㎡単価（円）
    df_filtered['㎡単価_円'] = (
        df_filtered['価格_万円'] / df_filtered['面積（㎡）']
    ) * 10000

    result = {}

    for pref in ['東京都', '神奈川県', '千葉県', '埼玉県']:
        top5 = (
            df_filtered[df_filtered['都道府県名'] == pref]
            .groupby('市区町村名')['㎡単価_円']
            .mean()
            .sort_values()
            .head(5)
        )
        result[pref] = top5

    return result

def display_cost_performance(ranking_dict):
    print("-" * 30)
    print("【コスパ重視】1㎡あたりの価格が安い市区町村ランキング（各県TOP5）")

    for pref, top5 in ranking_dict.items():
        print(f"\n■ {pref}")
        # map関数を使って「,」付きの円表示に整えて表示
        print(top5.map('{:,.0f}円/㎡'.format))

def main():
    df = load_data(file_names, DATA_DIR)
    df_clean = clean_data(df)

    avg_price = calculate_average_price(df_clean)
    plot_average_price(avg_price)

    create_scatter_plot(df_clean)
    create_depreciation_plot(df_clean)

    cost_perf = calculate_cost_performance(df_clean)
    display_cost_performance(cost_perf)

if __name__ == "__main__":
    main()

