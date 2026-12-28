# AI-assisted development — draft evidence log

Review and supplement these entries with your actual commit references and executed verification. Do not present pending checks as completed. The quoted user prompts below come from the project conversation; the response excerpts are short descriptions of the actual proposed code and decisions.

| Type | Task / user prompt | AI proposal / excerpt | Decision and reference | Executed verification / outcome |
|---|---|---|---|---|
| Design | “לא. בוא נעשה את 6” | Exact timestamp lookups rather than prior CSV rows. | Adopted `build_count_lags` and `build_rolling_mean_24` in `features.py`. | User reported all 15 project tests passing at end of T06. |
| Design | “אני רוצה לעשות היום את חלק 10” | Four screens with separate functions and sidebar navigation, no fabricated outputs. | Adopted dashboard skeleton in `app.py` (PR #9). | Four screenshots and user terminal output showing 61 passing checks. |
| Implementation | “עזוב עכשיו להוריד, פשוט תגיד לי מה לפתוח ואיפה ואז אני העתיק ואדביק” | NumPy MAE/RMSE and validation of shape, length and finite inputs. | Adopted `evaluation.py` and `checks/test_evaluation.py` (PR #6). | User terminal showed 31 passing tests after merge. |
| Implementation | “אז תתחיל לעבוד ותעשה אתה את כל מה שצריך” | Separate offline training and shared prediction engine, saved models and interactive dashboard. | Upgrade adds `train_evaluate.py`, `forecast_engine.py`, `preprocessing.py`, `app.py`. | Twelve preprocessing checks plus 13 integration checks passed locally with synthetic fixtures and compatible stand-in implementations of repository dependencies. Original data and browser verification pending. |
| Checking / correction | User posted `assert not nan` failure in T06. | Initial `values.isna()` assignment aligned a datetime index with a numeric index, producing NaN flags. | Corrected to `values.isna().to_numpy()` in `features.py`. | User reported 10 passing checks after correction; later 15 passed. |
| Checking / correction | User posted `PSSecurityException` from Activate.ps1. | Initial activation instruction failed on the machine's PowerShell policy. | Rejected reliance on activation; directly invoked `.venv\\Scripts\\python.exe` for checks. | User terminal showed 9 passing checks after using direct interpreter. This is an environment correction; add another substantive modelling/checking correction if the course requires two code-design corrections. |

Additional substantive correction to review: the original rolling mean provenance stored only the last source timestamp. The upgraded input table explicitly presents the full t−24 through t−1 range. Verify the actual selected-hour table before counting this as an executed UI check.
