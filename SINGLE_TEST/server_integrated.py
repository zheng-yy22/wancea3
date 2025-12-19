"""
server_integrated.py
集成PatchCore + TTT4AS的Flask后端服务

功能：
- 模型管理（加载/卸载）
- 图像上传
- 真实推理调用
- 结果存储和历史查询
- 静态文件服务

作者：集成版本
日期：2024
"""



from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import os
import time
import sqlite3
import logging
from datetime import datetime

# 导入推理接口
import inference_api

import torch

device = torch.device("cpu")

###make db
def init_db(db_path='inference_data/detection_history.db'):
    """初始化数据库，创建 detection_history 表"""
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute('''
        CREATE TABLE IF NOT EXISTS detection_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            image_id TEXT,
            subset TEXT,
            result TEXT,
            anomaly_score REAL,
            threshold REAL,
            anomaly_ratio REAL,
            processing_time REAL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    conn.commit()
    conn.close()



# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
LOGGER = logging.getLogger(__name__)

# Flask应用初始化
app = Flask(__name__, static_folder='static', static_url_path='/static')
CORS(app)

# ==================== 配置参数 ====================

# 目录配置
MODEL_BASE_DIR = 'inference_data/infer_model'
UPLOADED_IMAGES_DIR = 'inference_data/uploaded_images'
HEATMAPS_DIR = 'inference_data/SAVE_heatmaps'
DATABASE_PATH = 'inference_data/detection.db'

# 支持的数据集
SUPPORTED_DATASETS = [
    'bottle', 'cable', 'capsule', 'carpet', 'grid',
    'hazelnut', 'leather', 'metal_nut', 'pill', 'screw',
    'tile', 'toothbrush', 'transistor', 'wood', 'zipper'
]

# TTT4AS默认参数
DEFAULT_PERCENTILE = 99
DEFAULT_SVM_C = 0.001

# ==================== 初始化 ====================

def ensure_directories():
    """确保所有必需目录存在"""
    os.makedirs(UPLOADED_IMAGES_DIR, exist_ok=True)
    os.makedirs(os.path.join(HEATMAPS_DIR, 'original'), exist_ok=True)
    os.makedirs(os.path.join(HEATMAPS_DIR, 'heatmap'), exist_ok=True)
    os.makedirs(os.path.join(HEATMAPS_DIR, 'overlay'), exist_ok=True)
    os.makedirs(os.path.join(HEATMAPS_DIR, 'contours'), exist_ok=True)
    LOGGER.info("All directories ensured")


# 内存存储
CURRENT_MODEL = {"path": None, "subset": None}
UPLOADED_IMAGES = {}  # {image_id: filepath}


# ==================== 数据库初始化 ====================

def get_db_connection():
    """创建数据库连接"""
    conn = sqlite3.connect(DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """初始化数据库"""
    if not os.path.exists(DATABASE_PATH):
        conn = get_db_connection()
        conn.execute('''
            CREATE TABLE IF NOT EXISTS detection_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                image_id TEXT NOT NULL,
                subset TEXT NOT NULL,
                threshold_mode TEXT NOT NULL,
                threshold_value REAL NOT NULL,
                anomaly_score REAL NOT NULL,
                result TEXT NOT NULL,
                anomaly_ratio REAL NOT NULL,
                num_regions INTEGER NOT NULL,
                original_path TEXT,
                heatmap_path TEXT,
                overlay_path TEXT,
                contours_path TEXT,
                processing_time REAL NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        ''')
        conn.commit()
        conn.close()
        LOGGER.info("Database initialized")


# ==================== API路由 ====================

@app.route('/')
def index():
    """主页"""
    return send_from_directory('static', 'index.html')


@app.route('/api/config', methods=['GET'])
def get_config():
    """获取系统配置"""
    return jsonify({
        "success": True,
        "supported_datasets": SUPPORTED_DATASETS,
        "threshold_modes": ["statistical", "adaptive","optimal", "both"],
        "current_model": CURRENT_MODEL
    })


@app.route('/api/set_model', methods=['POST'])
def set_model():
    """
    设置模型路径
    
    请求体:
    {
        "model_path": "inference_data/infer_model",  // 可选，默认使用配置的路径
        "subset": "bottle"  // 可选，用于验证
    }
    """
    data = request.get_json()
    model_path = data.get('model_path', MODEL_BASE_DIR)
    subset = data.get('subset', None)
    
    # 验证路径
    if not os.path.exists(model_path):
        return jsonify({
            "success": False, 
            "error": f"Model directory not found: {model_path}"
        }), 404
    
    # 如果指定了subset，验证该子集模型是否存在
    if subset:
        subset_path = os.path.join(model_path, subset)
        if not os.path.exists(subset_path):
            return jsonify({
                "success": False,
                "error": f"Subset model not found: {subset}"
            }), 404
        
        # 检查是否有.faiss文件
        faiss_files = [f for f in os.listdir(subset_path) if f.endswith('.faiss')]
        if not faiss_files:
            return jsonify({
                "success": False,
                "error": f"No .faiss files found in {subset_path}"
            }), 404
    
    CURRENT_MODEL['path'] = model_path
    CURRENT_MODEL['subset'] = subset
    
    LOGGER.info(f"Model set: {model_path}, subset: {subset}")
    
    return jsonify({
        "success": True,
        "message": "Model configuration updated",
        "model_path": model_path,
        "subset": subset
    })


@app.route('/api/upload_image', methods=['POST'])
def upload_image():
    """
    上传图像
    
    接收文件并保存到 uploaded_images 目录
    """
    file = request.files.get('image')
    if not file:
        return jsonify({"success": False, "error": "No file provided"}), 400
    
    # 生成唯一ID
    image_id = f"img_{int(time.time() * 1000)}"
    
    # 保存文件
    filename = f"{image_id}.png"
    filepath = os.path.join(UPLOADED_IMAGES_DIR, filename)
    file.save(filepath)
    
    # 存储路径
    UPLOADED_IMAGES[image_id] = filepath
    
    LOGGER.info(f"Image uploaded: {image_id}")
    
    return jsonify({
        "success": True,
        "image_id": image_id,
        "filename": filename
    })


@app.route('/api/detect', methods=['POST'])
def detect():
    """
    执行缺陷检测
    
    请求体:
    {
        "image_id": "img_1234567890",
        "subset": "bottle",
        "threshold_mode": "adaptive",  // statistical/adaptive/optimal/both
        "percentile": 99,  // 可选
        "svm_C": 0.001  // 可选
    }
    """
    ####
    import torch
    device = torch.device("cpu")
    ####
    data = request.get_json()
    
    # 获取参数
    image_id = data.get('image_id')
    subset = data.get('subset')
    threshold_mode = data.get('threshold_mode', 'adaptive')
    percentile = data.get('percentile', DEFAULT_PERCENTILE)
    svm_C = data.get('svm_C', DEFAULT_SVM_C)
    
    # 参数验证
    if not image_id:
        return jsonify({"success": False, "error": "image_id is required"}), 400
    
    if image_id not in UPLOADED_IMAGES:
        return jsonify({"success": False, "error": "image_id not found"}), 404
    
    if not subset:
        return jsonify({"success": False, "error": "subset is required"}), 400
    
    if subset not in SUPPORTED_DATASETS:
        return jsonify({
            "success": False,
            "error": f"Unsupported subset: {subset}",
            "supported": SUPPORTED_DATASETS
        }), 400
    
    if threshold_mode not in ['statistical', 'adaptive','optimal', 'both']:
        return jsonify({
            "success": False,
            "error": "Invalid threshold_mode"
        }), 400
    
    # 获取图像路径
    image_path = UPLOADED_IMAGES[image_id]
    
    # 记录日志
    logs = []
    logs.append(f"开始检测 - 图像ID: {image_id}")
    logs.append(f"数据集子集: {subset}")
    logs.append(f"阈值模式: {threshold_mode}")
    
    try:
        # ==================== 调用真实推理 ====================
        logs.append("加载PatchCore模型...")
        logs.append("图像预处理中...")
        logs.append("执行推理...")
        
        result = inference_api.run_inference(
            image_input=image_path,
            model_base_dir=MODEL_BASE_DIR,
            subset=subset,
            ##### 其他参数 #####
            device=torch.device("cpu"),
            # device=device,
            faiss_on_gpu=False,
            #######
            threshold_mode=threshold_mode,
            output_dir=HEATMAPS_DIR,
            image_id=image_id,
            gpu=0,
            # faiss_on_gpu=True,
            percentile=percentile,
            svm_C=svm_C
        )
        
        logs.append("推理完成")
        logs.append(f"异常分数: {result['anomaly_score']:.4f}")
        logs.append(f"使用阈值: {result['threshold']:.4f}")
        logs.append(f"检测结果: {result['result']}")
        
        # ==================== 保存到数据库 ====================
        conn = get_db_connection()
        conn.execute('''
            INSERT INTO detection_history (
                image_id, subset, threshold_mode, threshold_value,
                anomaly_score, result, anomaly_ratio, num_regions,
                original_path, heatmap_path, overlay_path, contours_path,
                processing_time
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            image_id,
            subset,
            threshold_mode,
            result['threshold'],
            result['anomaly_score'],
            result['result'],
            result['statistics']['anomaly_ratio'],
            result['statistics']['num_regions'],
            result['image_paths']['original'],
            result['image_paths']['heatmap'],
            result['image_paths']['overlay'],
            result['image_paths']['contours'],
            result['processing_time']
        ))
        conn.commit()
        conn.close()
        
        logs.append("结果已保存到数据库")
        
        # ==================== 构建返回结果 ====================
        response = {
            "success": True,
            "result": result['result'],
            "anomaly_score": result['anomaly_score'],
            "threshold": result['threshold'],
            "threshold_mode": result['threshold_mode'],
            "confidence": result['anomaly_score'],  # 兼容前端
            
            # 图片路径（相对于inference_data/）
            "images": {
                "original": f"/inference_data/{result['image_paths']['original']}",
                "heatmap": f"/inference_data/{result['image_paths']['heatmap']}",
                "overlay": f"/inference_data/{result['image_paths']['overlay']}",
                "contours": f"/inference_data/{result['image_paths']['contours']}"
            },
            
            # 统计信息
            "statistics": result['statistics'],
            
            # 处理时间
            "processing_time": result['processing_time'],
            
            # 日志
            "logs": logs
        }
        
        LOGGER.info(f"Detection completed: {image_id}, result: {result['result']}")
        
        return jsonify(response)
        
    except FileNotFoundError as e:
        error_msg = f"模型文件未找到: {str(e)}"
        LOGGER.error(error_msg)
        logs.append(f"错误: {error_msg}")
        return jsonify({
            "success": False,
            "error": error_msg,
            "logs": logs
        }), 404
        
    except Exception as e:
        error_msg = f"检测过程出错: {str(e)}"
        LOGGER.error(error_msg, exc_info=True)
        logs.append(f"错误: {error_msg}")
        return jsonify({
            "success": False,
            "error": error_msg,
            "logs": logs
        }), 500


@app.route('/api/history', methods=['GET'])
def get_history():
    """
    获取历史记录
    
    查询参数:
    - limit: 返回记录数量，默认50
    - subset: 过滤特定子集
    """
    limit = request.args.get('limit', 50, type=int)
    subset = request.args.get('subset', None)
    
    conn = get_db_connection()
    
    if subset:
        records = conn.execute(
            'SELECT * FROM detection_history WHERE subset = ? ORDER BY created_at DESC LIMIT ?',
            (subset, limit)
        ).fetchall()
    else:
        records = conn.execute(
            'SELECT * FROM detection_history ORDER BY created_at DESC LIMIT ?',
            (limit,)
        ).fetchall()
    
    conn.close()
    
    history_list = [dict(record) for record in records]
    
    return jsonify({
        "success": True,
        "count": len(history_list),
        "history": history_list
    })


@app.route('/api/history/<int:record_id>', methods=['GET'])
def get_history_detail(record_id):
    """获取单条历史记录详情"""
    conn = get_db_connection()
    record = conn.execute(
        'SELECT * FROM detection_history WHERE id = ?',
        (record_id,)
    ).fetchone()
    conn.close()
    
    if record is None:
        return jsonify({"success": False, "error": "Record not found"}), 404
    
    return jsonify({
        "success": True,
        "record": dict(record)
    })


@app.route('/api/statistics', methods=['GET'])
def get_statistics():
    """获取统计信息"""
    conn = get_db_connection()
    
    # 总检测次数
    total_count = conn.execute('SELECT COUNT(*) FROM detection_history').fetchone()[0]
    
    # 异常数量
    defect_count = conn.execute(
        "SELECT COUNT(*) FROM detection_history WHERE result = 'defect'"
    ).fetchone()[0]
    
    # 各子集统计
    subset_stats = conn.execute('''
        SELECT subset, COUNT(*) as count,
               SUM(CASE WHEN result = 'defect' THEN 1 ELSE 0 END) as defects
        FROM detection_history
        GROUP BY subset
    ''').fetchall()
    
    conn.close()
    
    return jsonify({
        "success": True,
        "total_detections": total_count,
        "total_defects": defect_count,
        "defect_rate": defect_count / total_count if total_count > 0 else 0,
        "subset_statistics": [dict(row) for row in subset_stats]
    })


# ==================== 静态文件服务 ====================

@app.route('/inference_data/<path:filename>')
def serve_inference_data(filename):
    """提供inference_data目录下的文件"""
    return send_from_directory('inference_data', filename)


# ==================== 启动服务 ====================

if __name__ == '__main__':
    # 初始化
    ensure_directories()
    init_db()
    
    LOGGER.info("="*60)
    LOGGER.info("Flask Server Starting...")
    LOGGER.info(f"Model Base Directory: {MODEL_BASE_DIR}")
    LOGGER.info(f"Supported Datasets: {', '.join(SUPPORTED_DATASETS)}")
    LOGGER.info("="*60)
    
    # 初始化数据库
    # init_db(db_path='inference_data/detection_history.db')
    init_db()
    # 启动服务
    app.run(
        host='0.0.0.0',
        port=5000,
        debug=True,
        threaded=True
    )