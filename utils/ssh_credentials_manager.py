# SSH凭证管理器
import json
import os
from cryptography.fernet import Fernet

class SSHCredentialsManager:
    def __init__(self):
        self.credentials_file = 'ssh_credentials.enc'
        self.key_file = 'ssh_key.key'
        self._load_or_create_key()

    def _load_or_create_key(self):
        if os.path.exists(self.key_file):
            with open(self.key_file, 'rb') as f:
                self.key = f.read()
        else:
            self.key = Fernet.generate_key()
            with open(self.key_file, 'wb') as f:
                f.write(self.key)
        self.cipher = Fernet(self.key)

    def save_credentials(self, ssh_cmd, password):
        credentials = {
            'ssh_cmd': ssh_cmd,
            'password': password
        }
        encrypted_data = self.cipher.encrypt(json.dumps(credentials).encode())
        with open(self.credentials_file, 'wb') as f:
            f.write(encrypted_data)

    def load_credentials(self):
        if not os.path.exists(self.credentials_file):
            return None, None
        
        try:
            with open(self.credentials_file, 'rb') as f:
                encrypted_data = f.read()
            decrypted_data = self.cipher.decrypt(encrypted_data)
            credentials = json.loads(decrypted_data.decode())
            return credentials['ssh_cmd'], credentials['password']
        except Exception:
            return None, None
