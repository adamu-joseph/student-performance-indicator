# ### 3. Cleaning & Labeling (`data_cleaning_step`)

# **Purpose**: Clean and prepare raw data for validation and modeling

# **Responsibilities**:
# - **Column normalization**: Strip whitespace from column names
# - **Null handling**: Drop rows where all fields are null
# - **Deduplication**: Remove duplicate rows
# - **Target validation**: Confirm target column exists in dataset
# - **Type conversion**: Convert target column to numeric if specified (with error coercion)
# - **Target cleaning**: Drop rows with null target values
# - **String normalization**: Strip whitespace from all object-type columns
# - **Empty dataset check**: Raise error if no valid records remain after cleaning
# - **Shape tracking**: Return cleaned DataFrame shape for metadata

# **Input**: DataIngestion object, raw DataFrame  
# **Output**: Cleaned pandas DataFrame, tuple of (rows, columns)

def clean_and_label(self, data: pd.DataFrame) -> pd.DataFrame:
        """Clean records by:

        1. Dropping rows where all fields are null
        2. Drops duplicate rows
        3. Drops rows where the target column is null

        Args:
            data: The raw dataset (pd.DataFrame) to clean and label.

        Returns:
            A cleaned and labeled pd.DataFrame."""

        cleaned = data.copy()
        cleaned.columns = [str(column).strip() for column in cleaned.columns]
        cleaned = cleaned.dropna(how="all").drop_duplicates().reset_index(drop=True)

        # Validate the target column and clean the data
        cleaned, shape = self._validate_target_column(cleaned)
        return cleaned, shape

    def _validate_target_column(self, cleaned: pd.DataFrame) -> tuple[pd.DataFrame, tuple[int, int]]:
        if self.config.target_column not in cleaned.columns:
            logger.error(f"Dataset must contain '{self.config.target_column}'")
            raise ValueError(f"Dataset must contain '{self.config.target_column}'")

        if isinstance(self.config.dtype_target, int):
            logger.info(
                f"Converting target column '{self.config.target_column}' to numeric values"
            )

            try:
                cleaned[self.config.target_column] = pd.to_numeric(
                    cleaned[self.config.target_column], errors="coerce"
                )
            except ValueError as exc:
                raise ValueError(
                    f"Target column '{self.config.target_column}' contains an unconvertable data field"
                ) from exc

        cleaned = cleaned.dropna(subset=[self.config.target_column]).copy()
        for column in cleaned.select_dtypes(include="object").columns:
            cleaned[column] = cleaned[column].astype(str).str.strip()

        if cleaned.empty:
            logger.error("Dataset contains no valid records after cleaning")
            raise ValueError("Dataset contains no valid records after cleaning")

        return cleaned, cleaned.shape
