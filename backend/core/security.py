from pwdlib import PasswordHash


# 创建密码哈希工具，使用推荐的 Argon2 算法
password_hasher = PasswordHash.recommended()


def hash_password(password: str) -> str:
    """将明文密码转换为哈希值，用于用户注册"""

    return password_hasher.hash(password)


def verify_password(password: str, hashed_password: str) -> bool:
    """验证用户输入的密码是否正确，用于用户登录"""

    return password_hasher.verify(password, hashed_password)


if __name__ == "__main__":
    # 模拟用户注册
    password = "123456"
    hashed_password = hash_password(password)

    print("密码哈希值：", hashed_password)

    # 模拟用户登录
    print("正确密码验证：", verify_password("123456", hashed_password))
    print("错误密码验证：", verify_password("654321", hashed_password))