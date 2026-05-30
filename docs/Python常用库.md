# Python 常用库速查

## 数据处理

### NumPy
NumPy 是 Python 科学计算的基础库，提供高性能的多维数组对象和数学运算函数。

核心功能：
- ndarray：高效的多维数组，支持广播运算
- 线性代数：矩阵乘法、求逆、特征值分解
- 随机数生成：各种分布的随机数
- 傅里叶变换

常用操作示例：
- np.array([1, 2, 3]) 创建数组
- np.zeros((3, 4)) 创建全零矩阵
- np.dot(a, b) 矩阵乘法
- np.mean(arr) 求均值

### Pandas
Pandas 是数据分析的核心库，提供 DataFrame 和 Series 两种数据结构。

核心功能：
- 数据读取：支持 CSV、Excel、SQL、JSON 等格式
- 数据清洗：缺失值处理、重复值删除、类型转换
- 数据聚合：groupby、pivot_table、merge
- 时间序列处理

常用操作：
- pd.read_csv("data.csv") 读取 CSV
- df.head() 查看前几行
- df.describe() 统计描述
- df.groupby("col").mean() 分组聚合

## Web 框架

### FastAPI
FastAPI 是一个现代的高性能 Web 框架，基于 Python 类型提示自动生成文档。

特点：
- 性能极高，接近 Node.js 和 Go
- 自动生成 OpenAPI 文档
- 基于 Pydantic 的数据验证
- 原生支持异步

### Flask
Flask 是一个轻量级 Web 框架，适合小型项目和 API 服务。

特点：
- 极简核心，通过扩展添加功能
- 学习曲线平缓
- 社区庞大，插件丰富

### Django
Django 是一个全功能 Web 框架，内置 ORM、Admin、认证系统等。

特点：
- "开箱即用"，内置大量功能
- 自带后台管理系统
- ORM 功能强大
- 适合大型项目

## 机器学习

### Scikit-learn
Scikit-learn 是经典机器学习的标准库，提供统一的 API 接口。

支持的算法：
- 分类：SVM、随机森林、逻辑回归、KNN
- 回归：线性回归、决策树回归、岭回归
- 聚类：K-Means、DBSCAN、层次聚类
- 降维：PCA、t-SNE、UMAP
- 特征工程：标准化、编码、特征选择

### PyTorch
PyTorch 是最流行的深度学习框架，由 Meta 开发。

核心概念：
- Tensor：类似 NumPy 的多维数组，支持 GPU 加速
- Autograd：自动微分引擎
- nn.Module：神经网络模块
- DataLoader：数据批量加载

特点：
- 动态计算图，调试方便
- Pythonic 的 API 设计
- 社区活跃，学术界首选
- 支持分布式训练

### TensorFlow
TensorFlow 是 Google 开发的深度学习框架。

特点：
- 通过 Keras 提供高层 API
- TensorBoard 可视化工具
- TensorFlow Lite 支持移动端部署
- TensorFlow Serving 支持生产级部署

## 自然语言处理

### Transformers（Hugging Face）
Hugging Face Transformers 库提供了大量预训练模型和统一的 API。

支持的任务：
- 文本分类
- 命名实体识别
- 问答系统
- 文本生成
- 翻译
- 摘要

常用模型：BERT、GPT-2、T5、LLaMA、Qwen 等。

### spaCy
spaCy 是工业级 NLP 库，专注于性能和易用性。

功能：
- 分词
- 词性标注
- 命名实体识别
- 依存句法分析
- 词向量

### jieba
jieba 是最流行的中文分词库。

三种分词模式：
- 精确模式：将句子最精确地切开
- 全模式：扫描所有可能的词语
- 搜索引擎模式：在精确模式基础上对长词再次切分
