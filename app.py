import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from io import BytesIO
import base64

st.set_page_config(page_title="CSV 数据探索工具", layout="wide", page_icon="📊")

@st.cache_data
def get_file_size(size_bytes):
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.2f} KB"
    else:
        return f"{size_bytes / (1024 * 1024):.2f} MB"

@st.cache_data
def detect_outliers_iqr(_df, column):
    if _df[column].dtype not in ['int64', 'float64']:
        return pd.Series([False] * len(_df))
    Q1 = _df[column].quantile(0.25)
    Q3 = _df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    return (_df[column] < lower_bound) | (_df[column] > upper_bound)

@st.cache_data
def infer_column_type(_series):
    if pd.api.types.is_numeric_dtype(_series):
        return '数值'
    elif pd.api.types.is_datetime64_any_dtype(_series):
        return '日期'
    elif pd.api.types.is_categorical_dtype(_series) or _series.nunique() / len(_series) < 0.1:
        return '类别'
    else:
        return '文本'

def convert_column_type(df, column, target_type):
    if target_type == '数值':
        df[column] = pd.to_numeric(df[column], errors='coerce')
    elif target_type == '文本':
        df[column] = df[column].astype(str)
    elif target_type == '日期':
        df[column] = pd.to_datetime(df[column], errors='coerce')
    elif target_type == '类别':
        df[column] = df[column].astype('category')
    return df

def get_download_link_csv(df, filename):
    csv = df.to_csv(index=False)
    b64 = base64.b64encode(csv.encode()).decode()
    href = f'<a href="data:file/csv;base64,{b64}" download="{filename}">📥 下载 CSV 文件</a>'
    return href

def get_download_link_image(fig, filename):
    img_bytes = fig.to_image(format="png", width=1200, height=700, scale=2)
    b64 = base64.b64encode(img_bytes).decode()
    href = f'<a href="data:image/png;base64,{b64}" download="{filename}">📥 下载图表 (PNG)</a>'
    return href

@st.cache_data
def recommend_chart_type(x_type, y_type):
    if x_type == '数值' and y_type == '数值':
        return ['散点图', '折线图', '热力图']
    elif x_type == '类别' and y_type == '数值':
        return ['柱状图', '箱线图', '折线图']
    elif x_type == '数值' and y_type == '类别':
        return ['柱状图', '箱线图']
    elif x_type == '类别' and y_type == '类别':
        return ['热力图']
    elif x_type == '日期' and y_type == '数值':
        return ['折线图', '面积图', '柱状图']
    else:
        return ['柱状图']

@st.cache_data
def prepare_bar_data(_df, x_col, y_col):
    y_is_numeric = _df[y_col].dtype in ['int64', 'float64']
    if _df[x_col].dtype in ['int64', 'float64'] and y_is_numeric:
        agg_df = _df.groupby(x_col)[y_col].mean().reset_index()
        return agg_df, y_col, f'{y_col} 按 {x_col} 分组平均值'
    else:
        if y_is_numeric:
            agg_df = _df.groupby(x_col)[y_col].mean().reset_index()
            return agg_df, y_col, f'{y_col} 按 {x_col} 分组平均值'
        else:
            agg_df = _df.groupby(x_col).size().reset_index(name='计数')
            return agg_df, '计数', f'计数 按 {x_col} 分组'

@st.cache_data
def prepare_sorted_data(_df, x_col):
    return _df.sort_values(x_col)

@st.cache_data
def prepare_heatmap_data(_df, x_col, y_col):
    if _df[x_col].dtype in ['int64', 'float64'] and _df[y_col].dtype in ['int64', 'float64']:
        corr_matrix = _df[[x_col, y_col]].corr()
        return corr_matrix, True
    else:
        cross_tab = pd.crosstab(_df[x_col], _df[y_col])
        return cross_tab, False

def create_chart(df, x_col, y_col, chart_type, color_col=None):
    if chart_type == '散点图':
        fig = px.scatter(df, x=x_col, y=y_col, color=color_col, title=f'{y_col} vs {x_col} (散点图)')
    elif chart_type == '折线图':
        sorted_df = prepare_sorted_data(df, x_col)
        fig = px.line(sorted_df, x=x_col, y=y_col, color=color_col, title=f'{y_col} vs {x_col} (折线图)')
    elif chart_type == '柱状图':
        agg_df, display_y, title_text = prepare_bar_data(df, x_col, y_col)
        fig = px.bar(agg_df, x=x_col, y=display_y, title=title_text)
    elif chart_type == '箱线图':
        fig = px.box(df, x=x_col, y=y_col, color=color_col, title=f'{y_col} 按 {x_col} 分布 (箱线图)')
    elif chart_type == '热力图':
        matrix_data, is_corr = prepare_heatmap_data(df, x_col, y_col)
        if is_corr:
            fig = px.imshow(matrix_data, text_auto=True, title=f'{x_col} 与 {y_col} 相关性热力图')
        else:
            fig = px.imshow(matrix_data, text_auto=True, title=f'{x_col} 与 {y_col} 交叉热力图')
    elif chart_type == '面积图':
        sorted_df = prepare_sorted_data(df, x_col)
        fig = px.area(sorted_df, x=x_col, y=y_col, color=color_col, title=f'{y_col} vs {x_col} (面积图)')
    else:
        fig = px.bar(df, x=x_col, y=y_col, title=f'{y_col} vs {x_col}')
    
    fig.update_layout(height=600)
    return fig

@st.cache_data
def load_csv_data(file_bytes):
    return pd.read_csv(BytesIO(file_bytes))

def main():
    st.title("📊 CSV 数据探索工具")
    st.markdown("---")
    
    with st.sidebar:
        st.header("📁 数据上传")
        uploaded_file = st.file_uploader("上传 CSV 文件", type=['csv'], help="支持拖拽上传")
        
        if 'df' in st.session_state and st.session_state.df is not None:
            df = st.session_state.df
            st.success(f"✅ 文件已加载: {st.session_state.filename}")
            
            st.subheader("📋 文件信息")
            col1, col2 = st.columns(2)
            with col1:
                st.metric("行数", f"{len(df):,}")
                st.metric("列数", f"{df.shape[1]}")
            with col2:
                st.metric("文件大小", st.session_state.file_size)
                st.metric("内存使用", f"{df.memory_usage(deep=True).sum() / (1024*1024):.2f} MB")
            
            st.markdown("---")
            st.header("🔄 重置数据")
            if st.button("🔄 重新加载原始数据", use_container_width=True):
                st.session_state.df = st.session_state.original_df.copy()
                st.rerun()
    
    if 'df' not in st.session_state or st.session_state.df is None:
        if uploaded_file is not None:
            try:
                file_bytes = uploaded_file.getvalue()
                df = load_csv_data(file_bytes)
                st.session_state.df = df
                st.session_state.original_df = df.copy()
                st.session_state.filename = uploaded_file.name
                st.session_state.file_size = get_file_size(uploaded_file.size)
                st.rerun()
            except Exception as e:
                st.error(f"读取文件失败: {e}")
        else:
            st.info("👈 请在左侧边栏上传 CSV 文件开始分析")
            st.markdown("### 功能说明")
            st.markdown("""
            - **📁 数据上传**: 拖拽或点击上传 CSV 文件
            - **🧹 数据清洗**: 处理缺失值、转换类型、检测异常值
            - **📈 数据分析**: 可视化图表、统计摘要、数据筛选
            - **💾 数据导出**: 导出清洗后的数据和图表
            """)
            return
    
    df = st.session_state.df
    
    tab1, tab2, tab3, tab4 = st.tabs(["📋 数据预览", "🧹 数据清洗", "📈 数据分析", "💾 数据导出"])
    
    with tab1:
        st.header("📋 数据预览")
        col1, col2 = st.columns([3, 1])
        with col1:
            st.subheader("前 10 行数据")
            st.dataframe(df.head(10), use_container_width=True, height=400)
        with col2:
            st.subheader("列信息")
            col_info = pd.DataFrame({
                '列名': df.columns,
                '类型': df.dtypes.astype(str),
                '非空值': df.notna().sum().values,
                '缺失值': df.isna().sum().values,
                '唯一值': df.nunique().values
            })
            st.dataframe(col_info, use_container_width=True, height=400, hide_index=True)
        
        st.markdown("---")
        st.subheader("数据形状")
        st.info(f"数据集包含 **{df.shape[0]}** 行和 **{df.shape[1]}** 列，共 **{df.shape[0] * df.shape[1]:,}** 个数据点")
    
    with tab2:
        st.header("🧹 数据清洗")
        
        clean_col1, clean_col2 = st.columns([1, 1])
        
        with clean_col1:
            st.subheader("1️⃣ 缺失值处理")
            missing_counts = df.isna().sum()
            missing_cols = missing_counts[missing_counts > 0]
            
            if len(missing_cols) == 0:
                st.success("🎉 数据集中没有缺失值！")
            else:
                st.warning(f"⚠️ 发现 {len(missing_cols)} 列存在缺失值")
                missing_df = pd.DataFrame({
                    '列名': missing_cols.index,
                    '缺失数量': missing_cols.values,
                    '缺失比例': (missing_cols.values / len(df) * 100).round(2)
                })
                st.dataframe(missing_df, use_container_width=True, hide_index=True)
                
                st.markdown("#### 处理方式")
                target_col = st.selectbox("选择目标列", missing_cols.index, key='missing_col')
                method = st.radio(
                    "选择处理方法",
                    ["删除缺失行", "填充均值", "填充中位数", "填充固定值"],
                    key='missing_method'
                )
                
                if method == "填充固定值":
                    fill_value = st.text_input("输入填充值", key='fill_value')
                
                if st.button("应用处理", type="primary", key='apply_missing'):
                    if method == "删除缺失行":
                        df = df.dropna(subset=[target_col])
                        st.success(f"已删除 {missing_counts[target_col]} 行缺失数据")
                    elif method == "填充均值":
                        if df[target_col].dtype in ['int64', 'float64']:
                            df[target_col] = df[target_col].fillna(df[target_col].mean())
                            st.success(f"已用均值 {df[target_col].mean():.4f} 填充")
                        else:
                            st.error("该列不是数值类型，无法使用均值填充")
                    elif method == "填充中位数":
                        if df[target_col].dtype in ['int64', 'float64']:
                            df[target_col] = df[target_col].fillna(df[target_col].median())
                            st.success(f"已用中位数 {df[target_col].median():.4f} 填充")
                        else:
                            st.error("该列不是数值类型，无法使用中位数填充")
                    elif method == "填充固定值":
                        if df[target_col].dtype in ['int64', 'float64']:
                            try:
                                df[target_col] = df[target_col].fillna(float(fill_value))
                                st.success(f"已用固定值 {fill_value} 填充")
                            except ValueError:
                                st.error("请输入有效的数值")
                        else:
                            df[target_col] = df[target_col].fillna(fill_value)
                            st.success(f"已用固定值 '{fill_value}' 填充")
                    st.session_state.df = df
                    st.rerun()
        
        with clean_col2:
            st.subheader("2️⃣ 数据类型转换")
            type_df = pd.DataFrame({
                '列名': df.columns,
                '当前类型': df.dtypes.astype(str),
                '推断类型': [infer_column_type(df[col]) for col in df.columns]
            })
            st.dataframe(type_df, use_container_width=True, hide_index=True)
            
            st.markdown("#### 手动修改类型")
            col_to_convert = st.selectbox("选择列", df.columns, key='convert_col')
            target_type = st.selectbox(
                "目标类型",
                ['数值', '文本', '日期', '类别'],
                key='target_type'
            )
            
            if st.button("转换类型", type="primary", key='apply_convert'):
                try:
                    df = convert_column_type(df, col_to_convert, target_type)
                    st.session_state.df = df
                    st.success(f"已将列 '{col_to_convert}' 转换为 {target_type} 类型")
                    st.rerun()
                except Exception as e:
                    st.error(f"转换失败: {e}")
        
        st.markdown("---")
        clean_col3, clean_col4 = st.columns([1, 1])
        
        with clean_col3:
            st.subheader("3️⃣ 异常值检测")
            numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
            
            if len(numeric_cols) == 0:
                st.info("没有数值型列可用于异常值检测")
            else:
                outlier_col = st.selectbox("选择要检测的列", numeric_cols, key='outlier_col')
                
                outliers_mask = detect_outliers_iqr(df, outlier_col)
                outlier_count = outliers_mask.sum()
                
                if outlier_count == 0:
                    st.success("🎉 未检测到异常值")
                else:
                    st.warning(f"⚠️ 检测到 {outlier_count} 个异常值 ({outlier_count/len(df)*100:.2f}%)")
                    
                    Q1 = df[outlier_col].quantile(0.25)
                    Q3 = df[outlier_col].quantile(0.75)
                    IQR = Q3 - Q1
                    lower = Q1 - 1.5 * IQR
                    upper = Q3 + 1.5 * IQR
                    
                    col_info1, col_info2, col_info3 = st.columns(3)
                    col_info1.metric("下界", f"{lower:.4f}")
                    col_info2.metric("上界", f"{upper:.4f}")
                    col_info3.metric("异常数量", outlier_count)
                    
                    fig_box = px.box(df, y=outlier_col, title=f'{outlier_col} 箱线图 (异常值检测)')
                    st.plotly_chart(fig_box, use_container_width=True)
                    
                    st.markdown("#### 处理方式")
                    outlier_method = st.radio(
                        "选择处理方法",
                        ["删除异常值", "替换为上下界值"],
                        key='outlier_method'
                    )
                    
                    if st.button("应用处理", type="primary", key='apply_outlier'):
                        if outlier_method == "删除异常值":
                            df = df[~outliers_mask]
                            st.success(f"已删除 {outlier_count} 个异常值")
                        else:
                            df.loc[df[outlier_col] < lower, outlier_col] = lower
                            df.loc[df[outlier_col] > upper, outlier_col] = upper
                            st.success(f"已将 {outlier_count} 个异常值替换为边界值")
                        st.session_state.df = df
                        st.rerun()
        
        with clean_col4:
            st.subheader("4️⃣ 列操作")
            
            st.markdown("#### 重命名列")
            rename_col = st.selectbox("选择要重命名的列", df.columns, key='rename_col')
            new_name = st.text_input("新列名", value=rename_col, key='new_name')
            
            if st.button("重命名", type="primary", key='apply_rename'):
                if new_name and new_name != rename_col:
                    df = df.rename(columns={rename_col: new_name})
                    st.session_state.df = df
                    st.success(f"已将列 '{rename_col}' 重命名为 '{new_name}'")
                    st.rerun()
            
            st.markdown("#### 删除列")
            cols_to_delete = st.multiselect("选择要删除的列", df.columns, key='delete_cols')
            
            if st.button("删除选中列", type="secondary", key='apply_delete'):
                if cols_to_delete:
                    df = df.drop(columns=cols_to_delete)
                    st.session_state.df = df
                    st.success(f"已删除列: {', '.join(cols_to_delete)}")
                    st.rerun()
    
    with tab3:
        st.header("📈 数据分析")
        
        filtered_df = df.copy()
        
        with st.expander("🔍 数据筛选器", expanded=True):
            st.markdown("### 筛选条件")
            filter_cols = st.multiselect("选择要筛选的列", df.columns, key='filter_cols')
            
            for col in filter_cols:
                col_type = infer_column_type(df[col])
                st.markdown(f"**{col}** ({col_type})")
                
                if col_type == '数值':
                    min_val = float(df[col].min())
                    max_val = float(df[col].max())
                    step = (max_val - min_val) / 100 if max_val != min_val else 0.01
                    range_val = st.slider(
                        f"选择范围",
                        min_value=min_val,
                        max_value=max_val,
                        value=(min_val, max_val),
                        step=step,
                        key=f'range_{col}'
                    )
                    filtered_df = filtered_df[(filtered_df[col] >= range_val[0]) & (filtered_df[col] <= range_val[1])]
                
                elif col_type == '日期':
                    min_date = df[col].min()
                    max_date = df[col].max()
                    date_range = st.date_input(
                        f"选择日期范围",
                        value=(min_date, max_date),
                        min_value=min_date,
                        max_value=max_date,
                        key=f'date_{col}'
                    )
                    if len(date_range) == 2:
                        filtered_df = filtered_df[(filtered_df[col] >= pd.Timestamp(date_range[0])) & (filtered_df[col] <= pd.Timestamp(date_range[1]))]
                
                elif col_type in ['类别', '文本']:
                    unique_vals = df[col].dropna().unique().tolist()
                    filter_type = st.radio(
                        "筛选方式",
                        ["多选", "文本包含"],
                        key=f'filter_type_{col}',
                        horizontal=True
                    )
                    
                    if filter_type == "多选":
                        selected = st.multiselect(
                            f"选择值",
                            unique_vals,
                            default=unique_vals,
                            key=f'multi_{col}'
                        )
                        if selected:
                            filtered_df = filtered_df[filtered_df[col].isin(selected)]
                    else:
                        search_text = st.text_input(f"输入包含的文本", key=f'search_{col}')
                        if search_text:
                            filtered_df = filtered_df[filtered_df[col].astype(str).str.contains(search_text, case=False, na=False)]
            
            st.info(f"筛选后数据: **{len(filtered_df)}** 行 (原始: {len(df)} 行)")
        
        st.markdown("---")
        
        analysis_col1, analysis_col2 = st.columns([3, 2])
        
        with analysis_col1:
            st.subheader("📊 数据可视化")
            
            viz_col1, viz_col2 = st.columns(2)
            with viz_col1:
                x_col = st.selectbox("选择 X 轴列", filtered_df.columns, key='x_col')
            with viz_col2:
                y_col = st.selectbox("选择 Y 轴列", filtered_df.columns, index=min(1, len(filtered_df.columns)-1), key='y_col')
            
            x_type = infer_column_type(filtered_df[x_col])
            y_type = infer_column_type(filtered_df[y_col])
            
            recommended_types = recommend_chart_type(x_type, y_type)
            chart_type = st.selectbox(
                f"图表类型 (推荐: {', '.join(recommended_types)})",
                ['散点图', '折线图', '柱状图', '箱线图', '热力图', '面积图'],
                index=0 if recommended_types[0] in ['散点图', '折线图', '柱状图', '箱线图', '热力图', '面积图'] else 0,
                key='chart_type'
            )
            
            color_col = None
            categorical_cols = [col for col in filtered_df.columns if infer_column_type(filtered_df[col]) in ['类别', '文本']]
            if categorical_cols and chart_type in ['散点图', '箱线图', '折线图', '面积图']:
                use_color = st.checkbox("使用颜色分组", key='use_color')
                if use_color:
                    color_col = st.selectbox("选择分组列", categorical_cols, key='color_col')
            
            if len(filtered_df) > 0:
                try:
                    fig = create_chart(filtered_df, x_col, y_col, chart_type, color_col)
                    st.plotly_chart(fig, use_container_width=True, key='main_chart')
                    st.session_state.current_fig = fig
                except Exception as e:
                    st.error(f"图表生成失败: {e}")
            else:
                st.warning("没有数据可显示")
        
        with analysis_col2:
            st.subheader("📋 统计摘要")
            
            numeric_cols = filtered_df.select_dtypes(include=['int64', 'float64']).columns.tolist()
            
            if len(numeric_cols) == 0:
                st.info("没有数值型列可用于统计")
            else:
                stat_col = st.selectbox("选择列查看详细统计", numeric_cols, key='stat_col')
                
                stats = filtered_df[stat_col].describe()
                st.metric("均值", f"{stats['mean']:.4f}")
                st.metric("中位数", f"{stats['50%']:.4f}")
                st.metric("标准差", f"{stats['std']:.4f}")
                
                st.markdown("#### 分位数")
                q_col1, q_col2, q_col3, q_col4 = st.columns(4)
                q_col1.metric("最小值", f"{stats['min']:.4f}")
                q_col2.metric("25%", f"{stats['25%']:.4f}")
                q_col3.metric("75%", f"{stats['75%']:.4f}")
                q_col4.metric("最大值", f"{stats['max']:.4f}")
            
            st.markdown("---")
            st.subheader("📊 完整统计")
            if len(numeric_cols) > 0:
                full_stats = filtered_df[numeric_cols].describe().T
                st.dataframe(full_stats, use_container_width=True, height=300)
            else:
                st.info("没有数值型列")
        
        st.markdown("---")
        st.subheader("📋 筛选后数据预览")
        st.dataframe(filtered_df, use_container_width=True, height=300)
    
    with tab4:
        st.header("💾 数据导出")
        
        export_col1, export_col2 = st.columns(2)
        
        with export_col1:
            st.subheader("📄 导出数据")
            st.info(f"当前数据集: **{len(df)}** 行, **{df.shape[1]}** 列")
            
            csv_filename = st.text_input("CSV 文件名", value="cleaned_data.csv", key='csv_filename')
            
            st.markdown(get_download_link_csv(df, csv_filename), unsafe_allow_html=True)
            
            st.markdown("---")
            st.subheader("📋 数据预览")
            st.dataframe(df.head(20), use_container_width=True, height=300)
        
        with export_col2:
            st.subheader("🖼️ 导出图表")
            
            if 'current_fig' in st.session_state and st.session_state.current_fig is not None:
                st.info("当前分析面板的图表可导出")
                
                img_filename = st.text_input("图片文件名", value="chart.png", key='img_filename')
                
                st.plotly_chart(st.session_state.current_fig, use_container_width=True, key='export_chart')
                
                st.markdown(get_download_link_image(st.session_state.current_fig, img_filename), unsafe_allow_html=True)
            else:
                st.info("请先在「数据分析」面板生成图表")

if __name__ == "__main__":
    main()
