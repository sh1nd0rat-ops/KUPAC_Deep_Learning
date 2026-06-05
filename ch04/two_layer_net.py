import sys, os

# 親ディレクトリのファイルを読み込むための設定（commonフォルダを使うため）
sys.path.append(os.pardir)
import numpy as np
from common.functions import *
from common.gradient import numerical_gradient


class TwoLayerNet:
    """
    2層ニューラルネットワーク（隠れ層が1つのネットワーク）を構成する設計図。
    「予測 (predict) ➔ 誤差計算 (loss) ➔ 傾き計測 (numerical_gradient)」を統括する。
    """

    def __init__(self, input_size, hidden_size, output_size, weight_init_std=0.01):
        """
        【初期化メソッド】インスタンス（実体）が生成された瞬間に1回だけ動く。
        引数：入力の次元数（MNISTなら784）、隠れ層のノード数、出力の次元数（数字の10）
        """
        # self.params は、このAIが保持し続ける「固有の財産（パラメータ）」を格納する辞書
        self.params = {}

        # 重み W1, W2：学習をゼロから始めるため、ガウス分布（正規分布）の乱数で初期化
        # （※0で初期化するとすべてのノードが同じ動きをして学習が崩壊するため、小さな乱数にする）
        self.params["W1"] = weight_init_std * np.random.randn(input_size, hidden_size)
        self.params["W2"] = weight_init_std * np.random.randn(hidden_size, output_size)

        # バイアス b1, b2：こちらはすべて 0 の配列で初期化しても問題ない
        self.params["b1"] = np.zeros(hidden_size)
        self.params["b2"] = np.zeros(output_size)

    def predict(self, x):
        """
        【順伝播（推論）】入力データ x から、今の実力（W, b）を使ってスコアを予測する。
        引数 x：入力データ（1枚の画像、または複数枚をまとめたミニバッチ行列）
        """
        # self.params から現在のパラメータ（行列）を一時的に取り出す
        W1, W2 = self.params["W1"], self.params["W2"]
        b1, b2 = self.params["b1"], self.params["b2"]

        # 1層目の計算：行列の積を計算し、バイアスを足して、活性化関数（sigmoid）に通す
        a1 = np.dot(x, W1) + b1
        z1 = sigmoid(a1)

        # 2層目（出力層）の計算：次の層に流し、最後は合計確率が 1（100%）になるよう softmax に通す
        a2 = np.dot(z1, W2) + b2
        y = softmax(a2)

        return y  # 最終的な各クラス（数字の0〜9）への分類確率の配列を返す

    def loss(self, x, t):
        """
        【損失関数の計算】今の予測が、本当の正解（t）とどれくらいズレているかを測る。
        引数 t：正解ラベル（one-hot表現：[0, 0, 1, 0...] のような配列）
        """
        # 1. まずは今の実力で予測確率 y を出す
        y = self.predict(x)

        # 2. 交差エントロピー誤差を計算。「正解の確率を低く見積もっている」と、高いペナルティ値（loss）を返す
        return cross_entropy_error(y, t)

    def accuracy(self, x, t):
        """
        【認識精度（正解率）の測定】データ全体のうち、何％の画像に正解できたかを計算する。
        """
        y = self.predict(x)

        # np.argmax(..., axis=1) で、それぞれの行（データごと）で一番確率が高いインデックス（0〜9の数字）を抜き出す
        y = np.argmax(y, axis=1)
        t = np.argmax(t, axis=1)

        # y == t で [True, False, True...] というブール配列を作り、その合計（Trueの数）をデータ総数で割る
        # ※ x.shape[0] は、縦の長さ（＝今回入力された画像の総枚数）を取得している
        accuracy = np.sum(y == t) / float(x.shape[0])
        return accuracy

    def numerical_gradient(self, x, t):
        """
        【勾配の計算（数値微分版）】すべてのパラメータに対して、ほんの少し動かして戻す（+h, -h）を繰り返し、
        「lossを一番効率よく減らせるパラメータの調整向き・強さ（傾き）」を泥臭く計測する。
        """
        # 「パラメータ W を変えたときに、最終的な loss がどう変化するか」を捉えるためのダミー関数（lambda式）
        # ※ 外部の numerical_gradient が引数として要求する形に合わせている
        loss_W = lambda W: self.loss(x, t)

        grads = {}

        # 各パラメータ（W1, b1, W2, b2）のすべての要素について、1個ずつ微小な変化を与えて傾きを測定する。
        # 【重要トラップ！】計測後、x[idx] = tmp_val で元の値に必ずリセットしている。
        # なぜなら、関数によっては変数が絡み合い（例：Wとbの積）、前のループのズレが残ると次の次元の傾きが狂うから。
        grads["W1"] = numerical_gradient(loss_W, self.params["W1"])
        grads["b1"] = numerical_gradient(loss_W, self.params["b1"])
        grads["W2"] = numerical_gradient(loss_W, self.params["W2"])
        grads["b2"] = numerical_gradient(loss_W, self.params["b2"])

        return grads  # 計算された、元の params と全く同じ形状の「傾きのセット」を返す
