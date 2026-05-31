# クラスを定義し，インスタンスを作成してあいさつと別れを出力するスクリプト
class Man:  # 人を表すオブジェクトを作るための設計図
    def __init__(
        self, name
    ):  # インスタンスにすることで，他のメソッドや参照・変更できる（単に引数だとできない）
        self.name = name
        print("Initialized!")

    def hello(self):
        print(f"Hello {self.name}!")

    def goodbye(self):
        print(f"Good-bye {self.name}!")


m = Man("David")
m.hello()
m.goodbye()
