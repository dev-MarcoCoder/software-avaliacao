"""Configuração central (12-factor) via variáveis de ambiente."""
from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # ----------------------------------------------------------- aplicação --
    APP_NAME: str = "SRA API"
    API_PREFIX: str = "/api/v1"
    ENV: Literal["dev", "staging", "prod"] = "dev"
    TIMEZONE: str = "America/Sao_Paulo"
    CORS_ORIGINS: str = "http://localhost:5173,http://localhost:3000"

    # ------------------------------------------------------------- banco ----
    DATABASE_URL: str = (
        "postgresql+asyncpg://sra:sra@db:5432/sra"
    )
    DB_POOL_SIZE: int = 10
    DB_MAX_OVERFLOW: int = 20

    REDIS_URL: str = "redis://redis:6379/0"

    # -------------------------------------------------------- segurança -----
    JWT_SECRET: str = "troque-este-segredo-em-producao"
    JWT_ALG: str = "HS256"
    ACCESS_TOKEN_MINUTES: int = 15
    REFRESH_TOKEN_DAYS: int = 7
    LOGIN_MAX_FALHAS: int = 5
    LOGIN_MAX_FALHAS_IP: int = 30
    LOGIN_BLOQUEIO_MINUTOS: int = 15
    CODIGO_CADASTRO: str = ""
    CODIGO_CADASTRO_MAX_ERROS_IP: int = 30

    # Chave AES-256 (32 bytes) em base64 ou hex. Em produção vem de um KMS/Vault.
    BIOMETRIC_AES_KEY: str = ""

    # ------------------------------------------------- visão computacional --
    # pgvector      -> embeddings em claro, busca ANN no Postgres (rápido, escala)
    # encrypted_memory -> só o blob AES-256-GCM no banco; match em RAM
    MATCH_MODE: Literal["pgvector", "encrypted_memory"] = "pgvector"

    EMBEDDING_DIM: int = 512
    FACENET_WEIGHTS: str = "vggface2"          # ou 'casia-webface'
    DEVICE: str = "cpu"                        # 'cuda' quando houver GPU
    TORCH_THREADS: int = 2

    # MTCNN
    MTCNN_MIN_FACE_SIZE: int = 40
    MTCNN_THRESHOLDS: str = "0.6,0.7,0.7"
    MTCNN_FACTOR: float = 0.709
    MAX_FACES_PER_FRAME: int = 40

    # Match
    MATCH_THRESHOLD: float = 0.62              # similaridade de cosseno
    MATCH_MARGIN: float = 0.05                 # margem mínima sobre o 2º lugar
    MIN_EMBEDDINGS_PER_STUDENT: int = 3
    MAX_EMBEDDINGS_PER_STUDENT: int = 8

    # Qualidade / liveness
    MIN_FACE_PIXELS: int = 70
    MIN_BLUR_VARIANCE: float = 55.0
    LIVENESS_ENABLED: bool = True
    LIVENESS_THRESHOLD: float = 0.55
    LIVENESS_MIN_FRAMES: int = 3               # frames necessários p/ decidir
    LIVENESS_WINDOW_SECONDS: int = 12
    ANTISPOOF_MOLDURA: bool = True             # recusa rosto cercado por moldura reta

    # Janela de presença (defaults; a turma pode sobrescrever)
    JANELA_PRESENTE_MIN: int = 10
    JANELA_ATRASO_MIN: int = 30
    JANELA_CHAMADA_MIN: int = 50
    TOLERANCIA_ENTRADA_MIN: int = 15           # quão antes da aula a sala aceita
    AULA_MINUTOS_PADRAO: int = 50              # duração sugerida; cada turma define a sua

    # Dedupe: não reprocessa o mesmo aluno por N segundos
    RECOG_COOLDOWN_SECONDS: int = 20

    # ------------------------------------------- domínios de e-mail ---------
    # O domínio identifica o perfil e funciona como primeiro controle de
    # acesso: só quem tem e-mail institucional cria conta.
    EXIGIR_DOMINIO_EMAIL: bool = True
    DOMINIO_ALUNO: str = "aluno.com.br"
    DOMINIO_PROFESSOR: str = "professor.com.br"
    DOMINIO_ADMINISTRADOR: str = "admin.com.br"

    def dominio_do_perfil(self, perfil: str) -> str:
        return {
            "aluno": self.DOMINIO_ALUNO,
            "professor": self.DOMINIO_PROFESSOR,
            "administrador": self.DOMINIO_ADMINISTRADOR,
        }[perfil]

    # --------------------------------------------------------- LGPD ---------
    TERMO_VERSAO_ATUAL: str = "4.0"
    TERMO_SERVICO_EMAIL: str = "Gmail, do Google"
    TERMO_TITULO_TCC: str = ""
    TERMO_PESQUISADOR: str = ""
    TERMO_ORIENTADOR: str = ""
    TERMO_INSTITUICAO: str = ""
    TERMO_CURSO: str = ""
    TERMO_EMAIL_CONTATO: str = ""
    TERMO_DATA_EXCLUSAO: str = ""
    TERMO_CEP: str = ""
    AUDIT_RETENTION_DAYS: int = 180

    # --------------------------------------------------------- e-mail -------
    SMTP_HOST: str = ""
    SMTP_PORTA: int = 587
    SMTP_USUARIO: str = ""
    SMTP_SENHA: str = ""
    SMTP_TLS: bool = True
    EMAIL_REMETENTE: str = ""
    URL_PUBLICA: str = ""
    TOKEN_SENHA_MINUTOS: int = 30
    TOKEN_CONFIRMACAO_HORAS: int = 48
    EMAIL_MAX_PEDIDOS_CONTA: int = 3
    EMAIL_MAX_PEDIDOS_IP: int = 30

    # --------------------------------------------------------- backup -------
    BACKUP_DIR: str = "/backups"
    BACKUP_RETENCAO_DIAS: int = 14
    BACKUP_MAX_UPLOAD_MB: int = 200
    BACKUP_TIMEOUT_SEGUNDOS: int = 600

    # --------------------------------------------------------- Celery -------
    CELERY_BROKER_URL: str = "redis://redis:6379/1"
    CELERY_RESULT_BACKEND: str = "redis://redis:6379/2"

    @model_validator(mode="after")
    def _exigir_segredos_em_producao(self) -> "Settings":
        if self.ENV == "prod":
            if self.JWT_SECRET == "troque-este-segredo-em-producao" or len(self.JWT_SECRET) < 32:
                raise ValueError("defina um JWT_SECRET próprio em produção")
            if not self.BIOMETRIC_AES_KEY:
                raise ValueError("defina BIOMETRIC_AES_KEY em produção")
            if not self.CODIGO_CADASTRO.strip():
                raise ValueError("defina CODIGO_CADASTRO em produção")
        return self

    @field_validator("MTCNN_THRESHOLDS")
    @classmethod
    def _check_thresholds(cls, v: str) -> str:
        parts = [p for p in v.split(",") if p.strip()]
        if len(parts) != 3:
            raise ValueError("MTCNN_THRESHOLDS precisa de 3 valores")
        return v

    @property
    def mtcnn_thresholds(self) -> list[float]:
        return [float(p) for p in self.MTCNN_THRESHOLDS.split(",")]

    @property
    def email_ativo(self) -> bool:
        return bool(self.SMTP_HOST.strip())

    @property
    def url_publica(self) -> str:
        return self.URL_PUBLICA.strip() or (self.cors_origins[0] if self.cors_origins else "")

    @property
    def cors_origins(self) -> list[str]:
        return [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
