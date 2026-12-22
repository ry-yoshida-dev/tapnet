from dataclasses import dataclass


@dataclass(frozen=True)
class HubFile:
    """
    A checkpoint file on the Hugging Face Hub, with the upstream mirror it was published at.

    Parameters
    ----------
    repository_id : str
        Hugging Face Hub model repository.
    filename : str
        File name inside the repository.
    mirror_url : str
        The same file on Google Cloud Storage, as linked by the upstream README.
    """

    repository_id: str
    filename: str
    mirror_url: str

    @property
    def hub_url(self) -> str:
        """Direct download URL of the file on the Hugging Face Hub."""
        return f"https://huggingface.co/{self.repository_id}/resolve/main/{self.filename}"
