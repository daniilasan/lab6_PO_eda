import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

sns.set_style("whitegrid")                 # стиль seaborn: светлый фон с сеткой 
plt.rcParams['figure.figsize'] = (10, 6)   # размер окна в дюймах
plt.rcParams['figure.dpi'] = 100           # разрешение окна на экране
plt.rcParams['savefig.dpi'] = 150          # разрешение png
plt.rcParams['figure.autolayout'] = True   # автоотступы, чтобы заголовки и подписи не обрезались


def save_and_show(filename):
    # вынесли в функцию т.к. повторяется более 3 раз (по разу на каждую из 5 диаграмм)
    plt.savefig(filename, bbox_inches='tight')  # savefig сохраняет png, tight обрезает белые поля вокруг
    plt.show()  # show открывает окно, закрываем крестиком и код идёт дальше


# 1. Датасет: пробуем скачать с hugging face, если сеть не отвечает - берём сохранённую копию
url = "https://huggingface.co/datasets/datapizza-ai-lab/salaries/resolve/main/data/submissions.jsonl"
try:
    df = pd.read_json(url, lines=True)  # lines=True - файл построчный json (одна строка = одна анкета)
    df.to_csv('dataset.csv', index=False, encoding='utf-8')  # сырой датасет в csv до всех чисток, как требует задание
except Exception:
    df = pd.read_csv('dataset.csv')  # hugging face недоступен (таймаут), читаем локальную копию
print(f'исходный датасет: {df.shape[0]} строк, {df.shape[1]} столбцов')

# 3. Осмотр набора
print(df.head())      # head - первые 5 строк
print(df.tail())      # tail - последние 5 строк
df.info()             # info - типы столбцов и число непустых значений; без print, иначе в вывод упадёт лишний None
print(df.describe())  # describe - count, mean, std, min, квартили, max по числовым столбцам

# дубликаты ищем по всем столбцам: списки технологий не хэшируются, поэтому сравниваем строки как текст
rows_as_text = df.astype(str)          # astype(str) превращает списки в строки, и duplicated() перестаёт падать
duplicate_mask = rows_as_text.duplicated()  # маска повторов, считаем один раз
print(f'дубликатов: {duplicate_mask.sum()}')
df = df[~duplicate_mask]               # ~ инвертирует маску: оставляем всё, кроме повторов
del rows_as_text, duplicate_mask       # временные копии больше не нужны, освобождаем память
print(f'после удаления дубликатов: {df.shape[0]} строк')

# 4. Убираем списочные поля (не табличные признаки) и служебные valid/submittedAt вместо ID
df = df.drop(columns=['technologies', 'aiTechnologies', 'aiTaskTypes', 'aiUpdateSources',
                      'admiredTechnologies', 'valid', 'submittedAt'])
df = df.rename(columns={'salary': 'annual_salary'})  # rename - переименовываем поле, чтобы имя говорило само за себя
print('столбцы после удаления и переименования: ' + ', '.join(df.columns))

# выбросы режем правилом 1.5*IQR: за границами квартилей недостоверные анкеты вроде "миллион евро в год"
q1 = df['annual_salary'].quantile(0.25)
q3 = df['annual_salary'].quantile(0.75)
iqr = q3 - q1
lower_bound = q1 - 1.5 * iqr
upper_bound = q3 + 1.5 * iqr
keep = df['annual_salary'].isna() | ((df['annual_salary'] >= lower_bound) & (df['annual_salary'] <= upper_bound))
df = df[keep]  # пропуски зарплаты не выкидываем: их заполним по правилу в пункте 6
print(f'границы зарплат: {lower_bound:.0f}..{upper_bound:.0f} евро, осталось {df.shape[0]} строк')

sal = df['annual_salary'].dropna()  # столбец без пропусков берём один раз и дальше пользуемся им

# 5a. Гистограмма средствами pandas: по X интервалы зарплат, по Y сколько людей попало в интервал
plt.figure()
sal.plot(kind='hist', bins=35, edgecolor='black', linewidth=0.8, alpha=0.75, color='#7FB3D5')  # bins - число столбиков, edgecolor - обводка чтобы не сливались
plt.axvline(sal.median(), color='darkorange', linestyle='--', linewidth=1.5)  # axvline - вертикальная пунктирная линия медианы
plt.text(sal.median() + 800, plt.ylim()[1] * 0.9, f'медиана {sal.median():.0f} евро', color='darkorange', fontsize=10)
plt.title('Распределение годовых зарплат IT-специалистов', fontsize=13, fontweight='bold')
plt.xlabel('Годовая зарплата (евро)')
plt.ylabel('Количество специалистов')
plt.grid(axis='y', alpha=0.3)  # grid - сетка по Y, alpha - прозрачность линий
save_and_show('histogram_salary.png')

# 5b. Ящик с усами средствами matplotlib: коробка - квартили, оранжевая линия - медиана, усы - границы без выбросов
plt.figure()
plt.boxplot(sal, patch_artist=True,
            boxprops=dict(facecolor='#AECDE8', edgecolor='black'),
            medianprops=dict(color='darkorange', linewidth=2),
            flierprops=dict(marker='o', markersize=4, markerfacecolor='gray', alpha=0.6))
# числа подписываем прямо на рисунке, чтобы не высчитывать их по оси
plt.text(1.12, sal.median(), f'медиана {sal.median():.0f}', va='center', fontsize=10, color='darkorange')
plt.text(1.12, sal.quantile(0.25), f'Q1 {sal.quantile(0.25):.0f}', va='center', fontsize=10)
plt.text(1.12, sal.quantile(0.75), f'Q3 {sal.quantile(0.75):.0f}', va='center', fontsize=10)
plt.title('Boxplot годовых зарплат', fontsize=13, fontweight='bold')
plt.ylabel('Годовая зарплата (евро)')
plt.xticks([1], ['annual_salary'])
plt.grid(axis='y', alpha=0.3)
save_and_show('boxplot_salary.png')

# 5c. Круговая: размеры секторов - количество строк по каждому полу (номинативный признак)
plt.figure()
gender_counts = df['gender'].value_counts()  # value_counts - сколько анкет каждой категории (пропуски не считает)
percents = gender_counts / gender_counts.sum() * 100
wedges, texts, autotexts = plt.pie(
    gender_counts.values,
    autopct=lambda p: f'{p:.1f}%' if p >= 2 else '',  # внутрь пишем только крупные сектора, мелкие не влезут
    startangle=90, colors=sns.color_palette('pastel'),
    wedgeprops=dict(edgecolor='white', linewidth=1.5), textprops={'fontsize': 11})
# проценты мелких секторов выносим за круг по диагонали со стрелками, чтобы не наехали на заголовок
small_spots = [(-0.95, 0.95), (0.95, 0.95), (-1.15, 0.35), (1.15, 0.35)]
k = 0
for i, w in enumerate(wedges):
    if percents.iloc[i] < 2:
        ang = np.deg2rad((w.theta1 + w.theta2) / 2)  # середина сектора в радианах, оттуда тянем стрелку
        plt.annotate(f'{percents.iloc[i]:.1f}%', xy=(np.cos(ang), np.sin(ang)),
                     xytext=small_spots[k], ha='center', fontsize=10,
                     arrowprops=dict(arrowstyle='-', color='gray', lw=0.8))
        k += 1
plt.legend(gender_counts.index, title='Пол', loc='center left', bbox_to_anchor=(1.02, 0.5), frameon=False)
plt.title('Распределение респондентов по полу', fontsize=13, fontweight='bold')
plt.axis('equal')  # без equal круг превратится в овал
save_and_show('pie_chart_gender.png')

# 5d. Тепловая карта средствами seaborn: корреляции по всем парам числовых признаков
# для номинативных признаков корреляция не определена, поэтому в карту они не входят
plt.figure(figsize=(9, 7))
corr_matrix = df.select_dtypes(include=[np.number]).corr()
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0, square=True,
            linewidths=0.5, annot_kws={'fontsize': 10}, cbar_kws={'shrink': 0.8})  # annot - вывод значений в клетках
plt.title('Матрица корреляций числовых признаков', fontsize=13, fontweight='bold')
save_and_show('heatmap_correlation.png')

# 5e. Countplot средствами seaborn: группировка по двум номинативным признакам
plt.figure(figsize=(11, 6))
ax = sns.countplot(data=df, x='workMode', hue='educationType', palette='Set2', edgecolor='black', linewidth=0.7)
for container in ax.containers:            # containers - группы столбиков, по одной на каждое образование
    ax.bar_label(container, fontsize=9, padding=2)  # количество над каждым столбиком, включая мелкие
plt.title('Распределение режима работы по уровню образования', fontsize=13, fontweight='bold')
plt.xlabel('Режим работы')
plt.ylabel('Количество специалистов')
plt.legend(title='Уровень образования', bbox_to_anchor=(1.02, 1), loc='upper left', frameon=False)
plt.xticks(rotation=30)
save_and_show('countplot_workmode_education.png')

# 6. Пропуски: сначала смотрим, где они есть
missing = df.isnull().sum()
print(missing[missing > 0].sort_values(ascending=False))


def fill_missing_values(dataframe):
    # правило задания: целые - медиана, действительные - среднее, остальные - мода
    df_filled = dataframe.copy()
    for column in df_filled.columns:
        if df_filled[column].isnull().sum() == 0:
            continue
        values = df_filled[column].dropna()
        if values.empty:  # столбец целиком пустой, заполнять нечем
            continue
        if pd.api.types.is_numeric_dtype(values):
            # целочисленность проверяем по значениям, а не по dtype:
            # из-за пропусков pandas сам приводит целые столбцы к float
            if (values % 1 == 0).all():
                df_filled[column] = df_filled[column].fillna(int(values.median()))
            else:
                df_filled[column] = df_filled[column].fillna(values.mean())
        else:
            df_filled[column] = df_filled[column].fillna(values.mode()[0])  # mode()[0] - самое частое значение
    return df_filled


df_cleaned = fill_missing_values(df)
print(f'пропусков после заполнения: {df_cleaned.isnull().sum().sum()}')

# 7. normaltest на срезе не более 200 значений
sample_data = df_cleaned['annual_salary'].head(200)
statistic, p_value = stats.normaltest(sample_data)
print(f'normaltest: статистика {statistic:.4f}, p-value {p_value:.6f}')
print('распределение не нормальное' if p_value < 0.05 else 'распределение можно считать нормальным')

# 8. one-hot: каждый категориальный столбец превращается в набор столбцов-индикаторов
categorical_columns = df_cleaned.select_dtypes(include=['object', 'str']).columns.tolist()  
df_encoded = pd.get_dummies(df_cleaned, columns=categorical_columns, drop_first=False)
bool_cols = df_encoded.select_dtypes(include='bool').columns
df_encoded[bool_cols] = df_encoded[bool_cols].astype(np.uint8)  # True/False -> 1/0, чтобы csv был легче
print(f'до кодирования {df_cleaned.shape[1]} столбцов, после {df_encoded.shape[1]}')

# 9. Сохранение предобработанного набора
df_encoded.to_csv('processed_dataset.csv', index=False, encoding='utf-8')
print(f'сохранено processed_dataset.csv: {df_encoded.shape[0]} строк, {df_encoded.shape[1]} столбцов')